"""Browser control: one persistent Chromium profile, DOM/accessibility-first page reading, safe actions.

* Persistent profile (data/browser-profile) keeps you signed in between runs.
* Memory: a single context, one active page, capped V8 heap, heavy resources blocked, periodic restarts.
* Pages are read through the DOM and accessibility tree. Screenshots are only saved to logs/ for you;
  they are never sent to a model.
* The final "Submit" click goes through SubmitGuard, which refuses in dry-run mode and without approval.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playwright.async_api import (
    BrowserContext,
    Error as PlaywrightError,
    Frame,
    Locator,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeout,
    async_playwright,
)

from core.config import Settings
from core.models import FieldKind, FormField

log = logging.getLogger(__name__)

NETWORK_ERRORS = re.compile(r"ERR_(INTERNET_DISCONNECTED|NAME_NOT_RESOLVED|NETWORK_CHANGED|CONNECTION_(REFUSED|RESET|TIMED_OUT|CLOSED)|ADDRESS_UNREACHABLE|TIMED_OUT)")
CLOSED_ERRORS = re.compile(r"Target (page, context or browser )?(has been )?closed|Browser has been closed|Connection closed|browser has disconnected", re.I)


class BrowserClosedError(RuntimeError):
    pass


class NetworkDownError(RuntimeError):
    pass


def classify_error(exc: BaseException) -> type[Exception] | None:
    msg = str(exc)
    if CLOSED_ERRORS.search(msg):
        return BrowserClosedError
    if NETWORK_ERRORS.search(msg):
        return NetworkDownError
    return None


# --------------------------------------------------------------------------------------
# Browser manager
# --------------------------------------------------------------------------------------
class BrowserManager:
    """Owns the Playwright persistent context. Restartable after crashes or manual closure."""

    def __init__(self, settings: Settings, *, remote_debugging_port: int | None = None):
        self.settings = settings
        self.remote_debugging_port = remote_debugging_port
        self._pw: Playwright | None = None
        self._ctx: BrowserContext | None = None
        self._workflows = 0
        self._closed = True
        self._lock = asyncio.Lock()

    @property
    def launch_args(self) -> list[str]:
        b = self.settings.browser
        args = [
            f"--js-flags=--max-old-space-size={b.js_heap_mb}",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-sync",
            "--no-first-run",
            "--renderer-process-limit=3",
            "--disable-features=Translate,MediaRouter,OptimizationHints",
        ]
        if self.remote_debugging_port:
            args.append(f"--remote-debugging-port={self.remote_debugging_port}")
        return args

    async def start(self) -> BrowserContext:
        async with self._lock:
            if self._ctx is not None and self._alive():
                return self._ctx
            await self._close_unlocked()
            b = self.settings.browser
            self.settings.browser_profile_path.mkdir(parents=True, exist_ok=True)
            self._pw = await async_playwright().start()
            self._ctx = await self._pw.chromium.launch_persistent_context(
                str(self.settings.browser_profile_path),
                headless=b.headless,
                channel=b.channel,
                args=self.launch_args,
                viewport={"width": 1280, "height": 900},
                accept_downloads=False,
                user_agent=self.settings.rate_limits.user_agent if b.headless else None,
                service_workers="block",
            )
            self._ctx.set_default_timeout(b.page_timeout_ms)
            self._ctx.set_default_navigation_timeout(b.navigation_timeout_ms)
            if b.block_resource_types:
                blocked = set(b.block_resource_types)

                async def _route(route):  # type: ignore[no-untyped-def]
                    if route.request.resource_type in blocked:
                        await route.abort()
                    else:
                        await route.continue_()

                await self._ctx.route("**/*", _route)
            self._closed = False

            def _on_close(_: object) -> None:
                self._closed = True
                log.warning("browser context closed")

            self._ctx.on("close", _on_close)
            self._workflows = 0
            return self._ctx

    def _alive(self) -> bool:
        return self._ctx is not None and not self._closed

    async def new_page(self) -> Page:
        """A fresh page for one workflow; other pages are closed to bound memory."""
        if self._workflows >= self.settings.browser.restart_every_n_workflows:
            await self.restart()
        ctx = await self.start()
        try:
            for p in list(ctx.pages):
                await p.close()
            page = await ctx.new_page()
        except PlaywrightError as e:
            if classify_error(e) is BrowserClosedError:
                await self.restart()
                ctx = await self.start()
                page = await ctx.new_page()
            else:
                raise
        self._workflows += 1
        return page

    async def restart(self) -> None:
        async with self._lock:
            await self._close_unlocked()

    async def _close_unlocked(self) -> None:
        if self._ctx is not None:
            try:
                await self._ctx.close()
            except Exception:
                pass
        if self._pw is not None:
            try:
                await self._pw.stop()
            except Exception:
                pass
        self._ctx = None
        self._pw = None

    async def close(self) -> None:
        async with self._lock:
            await self._close_unlocked()

    @property
    def cdp_url(self) -> str | None:
        return f"http://127.0.0.1:{self.remote_debugging_port}" if self.remote_debugging_port else None


# --------------------------------------------------------------------------------------
# DOM form extraction (runs in every frame; pierces open shadow roots)
# --------------------------------------------------------------------------------------
EXTRACT_JS = r"""
(prefix) => {
  const out = [];
  const seenGroups = new Set();
  let n = 0;
  const textOf = (el) => (el ? (el.innerText || el.textContent || "") : "").replace(/\s+/g, " ").trim();
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none" && s.opacity !== "0";
  };
  const allElements = (root) => {
    const res = [];
    const walk = (node) => {
      for (const el of node.querySelectorAll("*")) {
        res.push(el);
        if (el.shadowRoot) walk(el.shadowRoot);
      }
    };
    walk(root);
    return res;
  };
  const els = allElements(document);
  // drop refs from earlier extractions (hidden steps of single-page forms keep them otherwise)
  for (const e of els) { if (e.hasAttribute("data-ia-ref")) e.removeAttribute("data-ia-ref"); }
  const byId = (root, id) => { try { return (root.getElementById ? root.getElementById(id) : root.querySelector("#" + CSS.escape(id))); } catch (e) { return null; } };
  const labelFor = (el) => {
    const root = el.getRootNode();
    const lb = el.getAttribute("aria-labelledby");
    if (lb) {
      const t = lb.split(/\s+/).map((id) => textOf(byId(root, id) || byId(document, id))).join(" ").trim();
      if (t) return t;
    }
    if (el.id) {
      try {
        const l = root.querySelector('label[for="' + CSS.escape(el.id) + '"]');
        if (l && textOf(l)) return textOf(l);
      } catch (e) {}
    }
    const anc = el.closest("label");
    if (anc) {
      const clone = anc.cloneNode(true);
      clone.querySelectorAll("select,option,input,textarea").forEach((c) => c.remove());
      const t = textOf(clone);
      if (t) return t;
    }
    if (el.getAttribute("aria-label")) return el.getAttribute("aria-label").trim();
    // nearest preceding text in the field's container
    let node = el;
    for (let i = 0; i < 4 && node; i++) {
      let sib = node.previousElementSibling;
      while (sib) {
        const t = textOf(sib);
        if (t && t.length < 300 && !sib.querySelector("input,select,textarea")) return t;
        sib = sib.previousElementSibling;
      }
      node = node.parentElement;
    }
    return el.getAttribute("placeholder") || el.getAttribute("title") || el.getAttribute("name") || "";
  };
  const groupLabel = (el) => {
    const fs = el.closest("fieldset");
    if (fs) { const lg = fs.querySelector("legend"); if (lg && textOf(lg)) return textOf(lg); }
    const rg = el.closest('[role="radiogroup"],[role="group"]');
    if (rg) {
      if (rg.getAttribute("aria-label")) return rg.getAttribute("aria-label");
      const lb = rg.getAttribute("aria-labelledby");
      if (lb) { const t = textOf(byId(el.getRootNode(), lb) || byId(document, lb)); if (t) return t; }
    }
    // container text before the first option
    let c = el.parentElement;
    for (let i = 0; i < 5 && c; i++) {
      const prev = c.previousElementSibling;
      if (prev && textOf(prev) && !prev.querySelector("input")) return textOf(prev);
      c = c.parentElement;
    }
    return el.name || "";
  };
  const optionLabel = (el) => {
    const root = el.getRootNode();
    if (el.id) { try { const l = root.querySelector('label[for="' + CSS.escape(el.id) + '"]'); if (l && textOf(l)) return textOf(l); } catch (e) {} }
    const anc = el.closest("label"); if (anc && textOf(anc)) return textOf(anc);
    if (el.getAttribute("aria-label")) return el.getAttribute("aria-label");
    const next = el.nextElementSibling; if (next && textOf(next)) return textOf(next);
    return el.value || "";
  };
  const isRequired = (el, label) =>
    el.required || el.getAttribute("aria-required") === "true" || /\*\s*$|\(required\)/i.test(label || "");
  const hintOf = (el) => {
    const d = el.getAttribute("aria-describedby");
    let t = d ? d.split(/\s+/).map((id) => textOf(byId(el.getRootNode(), id))).join(" ") : "";
    return (t + " " + (el.getAttribute("placeholder") || "")).trim().slice(0, 200);
  };
  const tag = (el) => { const r = prefix + "f" + (n++); el.setAttribute("data-ia-ref", r); return r; };

  for (const el of els) {
    const t = el.tagName.toLowerCase();
    const type = (el.getAttribute("type") || "").toLowerCase();
    const role = (el.getAttribute("role") || "").toLowerCase();
    if (t === "input" && ["hidden", "submit", "button", "reset", "image", "search"].includes(type)) continue;
    if (el.disabled || el.readOnly && t !== "input") continue;
    if (t === "input" && (type === "radio" || type === "checkbox")) {
      const name = el.name || "";
      const peers = name ? els.filter((e) => e.tagName === "INPUT" && e.type === type && e.name === name) : [el];
      if (type === "checkbox" && peers.length <= 1) {
        if (!visible(el) && !visible(el.closest("label") || el)) continue;
        const label = labelFor(el);
        out.push({ ref: tag(el), label, kind: "checkbox", required: isRequired(el, label), options: [], name,
                   current: el.checked ? "true" : "", hint: hintOf(el) });
        continue;
      }
      const key = type + ":" + name;
      if (seenGroups.has(key)) continue;
      seenGroups.add(key);
      if (!peers.some((p) => visible(p) || visible(p.closest("label") || p))) continue;
      const ref = prefix + "g" + (n++);
      peers.forEach((p, i) => p.setAttribute("data-ia-ref", ref + "_" + i));
      const label = groupLabel(el);
      out.push({ ref, label, kind: type === "radio" ? "radio" : "checkbox_group",
                 required: peers.some((p) => p.required) || /\*\s*$/.test(label), options: peers.map(optionLabel), name,
                 current: peers.filter((p) => p.checked).map(optionLabel).join("|"), hint: "" });
      continue;
    }
    if (t === "input" || t === "textarea" || t === "select" || role === "combobox" || (role === "textbox" && el.isContentEditable)) {
      if (t === "input" && el.getAttribute("role") === "combobox") { /* typeahead input */ }
      else if (role === "combobox" && t !== "input" && el.querySelector("input")) continue; // handled via inner input
      const isFile = type === "file";
      if (!isFile && !visible(el)) continue;
      let kind = "text";
      if (isFile) kind = "file";
      else if (t === "textarea" || el.isContentEditable) kind = "textarea";
      else if (t === "select") kind = "select";
      else if (role === "combobox" || el.getAttribute("aria-autocomplete") === "list" || el.getAttribute("aria-haspopup") === "listbox") kind = "combobox";
      else if (["email", "tel", "url", "number", "date", "password"].includes(type)) kind = type;
      const label = labelFor(el);
      const options = t === "select" ? [...el.options].map((o) => o.text.trim()) : [];
      const current = t === "select" ? (el.selectedIndex >= 0 ? el.options[el.selectedIndex].text.trim() : "") :
                      isFile ? (el.files && el.files.length ? el.files[0].name : "") : (el.value || el.textContent || "").trim();
      out.push({ ref: tag(el), label, kind, required: isRequired(el, label), options,
                 name: el.name || el.id || el.getAttribute("data-automation-id") || "",
                 maxLength: el.maxLength > 0 ? el.maxLength : null, current: current.slice(0, 500), hint: hintOf(el),
                 multiple: !!el.multiple });
    }
  }
  return out;
}
"""

PAGE_TEXT_JS = r"""
(maxChars) => {
  const t = (document.body ? document.body.innerText : "") || "";
  return t.replace(/\n{3,}/g, "\n\n").slice(0, maxChars);
}
"""


def _to_field(d: dict[str, Any], frame_index: int) -> FormField:
    kind = d.get("kind", "text")
    try:
        fk = FieldKind(kind)
    except ValueError:
        fk = FieldKind.TEXT
    label = re.sub(r"\s+", " ", d.get("label") or "").strip()
    return FormField(
        ref=d["ref"],
        label=label[:300],
        kind=fk,
        required=bool(d.get("required")),
        options=[o for o in (d.get("options") or []) if o][:200],
        name=d.get("name") or "",
        max_length=d.get("maxLength"),
        current_value=d.get("current") or "",
        frame=frame_index,
        hint=d.get("hint") or "",
    )


# --------------------------------------------------------------------------------------
# Page adapter: reading + acting on one page
# --------------------------------------------------------------------------------------
SUBMIT_TEXT = re.compile(r"^\s*(submit( application| my application)?|send application|apply( now)?|finish|complete application)\s*$", re.I)
NEXT_TEXT = re.compile(r"^\s*(next|continue|save (and|&) continue|next step|proceed|review( application)?)\s*$", re.I)
CONFIRM_TEXT = re.compile(
    r"thank(s| you) for (applying|your (application|interest))|application (has been |was )?(received|submitted|complete)|"
    r"we('ve| have) received your application|successfully (submitted|applied)|you('ve| have) (successfully )?applied",
    re.I,
)
MFA_TEXT = re.compile(r"verification code|security code|one[- ]time (pass)?code|two[- ]factor|2fa|authenticator app|enter the code (we|sent)|verify your (email|identity)|check your (email|phone) for a code", re.I)
CAPTCHA_FRAME = re.compile(r"recaptcha|hcaptcha|turnstile|challenges\.cloudflare|arkoselabs|funcaptcha|captcha", re.I)
CAPTCHA_TEXT = re.compile(r"verify (that )?you are (a )?human|are you a robot|complete the captcha|security check|unusual traffic|access denied|request blocked", re.I)
CLOSED_POSTING = re.compile(r"(job|position|posting|requisition) (is )?(no longer|not) (available|accepting|open)|this job (has )?(expired|been filled|closed)|no longer accepting applications|page (you requested )?(was )?not found", re.I)


@dataclass
class PageState:
    url: str
    title: str
    captcha: bool = False
    mfa: bool = False
    login: bool = False
    confirmation: bool = False
    closed_posting: bool = False
    errors: list[str] | None = None


class PageAdapter:
    def __init__(self, page: Page, settings: Settings):
        self.page = page
        self.settings = settings

    # ---- frames & locators ----
    def frames(self) -> list[Frame]:
        return list(self.page.frames)

    def locator(self, f: FormField) -> Locator:
        frames = self.frames()
        frame = frames[f.frame] if f.frame < len(frames) else self.page.main_frame
        return frame.locator(f'[data-ia-ref="{f.ref}"]')

    def group_member(self, f: FormField, index: int) -> Locator:
        frames = self.frames()
        frame = frames[f.frame] if f.frame < len(frames) else self.page.main_frame
        return frame.locator(f'[data-ia-ref="{f.ref}_{index}"]')

    # ---- navigation ----
    async def goto(self, url: str) -> None:
        try:
            await self.page.goto(url, wait_until="domcontentloaded")
        except PlaywrightError as e:
            kind = classify_error(e)
            if kind:
                raise kind(str(e)) from e
            raise
        await self.settle()

    async def settle(self, timeout_ms: int = 5000) -> None:
        try:
            await self.page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except PlaywrightTimeout:
            pass

    # ---- reading ----
    async def extract_fields(self) -> list[FormField]:
        fields: list[FormField] = []
        for i, frame in enumerate(self.frames()):
            try:
                raw = await frame.evaluate(EXTRACT_JS, f"{i}_")
            except PlaywrightError:
                continue  # cross-origin or detached frame
            fields.extend(_to_field(d, i) for d in raw)
        return fields

    async def text(self, max_chars: int = 6000) -> str:
        try:
            return await self.page.evaluate(PAGE_TEXT_JS, max_chars)
        except PlaywrightError:
            return ""

    async def aria_snapshot(self, max_chars: int = 9000) -> str:
        """Accessibility tree with [ref=eN] handles (Playwright 'ai' mode). Usable via `aria-ref=eN`."""
        try:
            snap = await self.page.locator("body").aria_snapshot(mode="ai")
        except PlaywrightError:
            return ""
        return snap[:max_chars]

    async def all_frames_text(self, max_chars: int = 8000) -> str:
        """Main page text plus same-origin child frames (iCIMS-style iframes)."""
        parts = [await self.text(max_chars)]
        for fr in self.frames()[1:]:
            if sum(len(p) for p in parts) >= max_chars:
                break
            try:
                parts.append(await fr.evaluate(PAGE_TEXT_JS, 3000))
            except PlaywrightError:
                continue
        return "\n".join(parts)[:max_chars]

    async def _visible_in_any_frame(self, selector: str) -> bool:
        for fr in self.frames():
            try:
                if await fr.locator(selector).count() > 0:
                    return True
            except PlaywrightError:
                continue
        return False

    async def state(self) -> PageState:
        text = await self.all_frames_text(8000)
        st = PageState(url=self.page.url, title=await self.page.title())
        st.confirmation = bool(CONFIRM_TEXT.search(text))
        st.closed_posting = bool(CLOSED_POSTING.search(text)) and not st.confirmation
        st.captcha = bool(CAPTCHA_TEXT.search(text)) or await self._captcha_frame_visible()
        has_otp = await self._visible_in_any_frame('input[autocomplete="one-time-code"]:visible')
        st.mfa = bool(MFA_TEXT.search(text)) and (has_otp or bool(re.search(r"enter (the|your) (verification|security)? ?code", text, re.I)))
        st.login = await self._visible_in_any_frame('input[type="password"]:visible')
        st.errors = await self.validation_errors()
        return st

    async def _captcha_frame_visible(self) -> bool:
        for fr in self.frames()[1:]:
            if CAPTCHA_FRAME.search(fr.url or ""):
                try:
                    el = await fr.frame_element()
                    if await el.is_visible():
                        box = await el.bounding_box()
                        # invisible reCAPTCHA badges are tiny; a challenge is not
                        if box and box["width"] > 120 and box["height"] > 60:
                            return True
                except PlaywrightError:
                    continue
        return False

    async def validation_errors(self) -> list[str]:
        js = r"""() => {
          const msgs = new Set();
          document.querySelectorAll('[aria-invalid="true"]').forEach(el => {
            const d = el.getAttribute('aria-describedby');
            const t = d ? d.split(/\s+/).map(id => (document.getElementById(id)||{}).innerText||'').join(' ') : '';
            msgs.add(((el.getAttribute('aria-label')||el.name||'field') + ': ' + t).trim().slice(0,200));
          });
          document.querySelectorAll('[role="alert"], .error, .field-error, .error-message, [data-automation-id="errorMessage"]').forEach(el => {
            const t = (el.innerText||'').trim(); if (t && el.offsetParent !== null) msgs.add(t.slice(0,200));
          });
          return [...msgs].slice(0, 20);
        }"""
        try:
            return await self.page.evaluate(js)
        except PlaywrightError:
            return []

    # ---- buttons ----
    async def _buttons(self, pattern: re.Pattern[str]) -> Locator | None:
        for frame in self.frames():
            cands = frame.locator('button:visible, input[type="submit"]:visible, [role="button"]:visible, a[role="button"]:visible')
            try:
                count = await cands.count()
            except PlaywrightError:
                continue
            for i in range(min(count, 80)):
                b = cands.nth(i)
                try:
                    txt = (await b.inner_text(timeout=1000)).strip() or (await b.get_attribute("value") or "") or (await b.get_attribute("aria-label") or "")
                except PlaywrightError:
                    continue
                if pattern.match(txt.strip()):
                    return b
        return None

    async def find_submit(self) -> Locator | None:
        return await self._buttons(SUBMIT_TEXT)

    async def find_next(self) -> Locator | None:
        return await self._buttons(NEXT_TEXT)

    async def click_text(self, pattern: str) -> bool:
        b = await self._buttons(re.compile(pattern, re.I))
        if b is None:
            return False
        await b.click()
        await self.settle()
        return True

    # ---- acting ----
    async def fill(self, f: FormField, value: str | bool | list[str] | Path) -> bool:
        """Fill one field. Returns True when the value appears to have been set."""
        loc = self.locator(f)
        try:
            if f.kind == FieldKind.FILE:
                await loc.set_input_files(str(value))
                return True
            if f.kind == FieldKind.CHECKBOX:
                await self._set_checkbox(loc, bool(value) if not isinstance(value, str) else value.lower() in ("true", "yes", "1"))
                return True
            if f.kind == FieldKind.SELECT:
                try:
                    await loc.select_option(label=str(value))
                except PlaywrightError:
                    await loc.select_option(value=str(value))
                return True
            if f.kind == FieldKind.RADIO:
                return await self._choose_option(f, [str(value)])
            if f.kind == FieldKind.CHECKBOX_GROUP:
                vals = value if isinstance(value, list) else [v.strip() for v in str(value).split("|")]
                return await self._choose_option(f, vals)
            if f.kind == FieldKind.COMBOBOX:
                return await self._combobox(loc, str(value))
            text = str(value)
            if f.max_length and len(text) > f.max_length:
                text = text[: f.max_length]
            await loc.fill(text)
            return True
        except PlaywrightError as e:
            kind = classify_error(e)
            if kind:
                raise kind(str(e)) from e
            log.info("fill failed for %r: %s", f.label, str(e).splitlines()[0])
            return False

    async def _set_checkbox(self, loc: Locator, checked: bool) -> None:
        try:
            await loc.set_checked(checked)
        except PlaywrightError:
            # styled checkboxes: click the label instead
            if (await loc.is_checked()) != checked:
                await loc.click(force=True)

    async def _choose_option(self, f: FormField, values: list[str]) -> bool:
        wanted = {v.strip().lower() for v in values}
        ok = False
        for i, opt in enumerate(f.options):
            if opt.strip().lower() in wanted:
                m = self.group_member(f, i)
                try:
                    await m.check()
                except PlaywrightError:
                    await m.click(force=True)
                ok = True
        return ok

    async def _combobox(self, loc: Locator, value: str) -> bool:
        await loc.click()
        try:
            await loc.fill(value)
        except PlaywrightError:
            await loc.press_sequentially(value, delay=30)
        opt = self.page.get_by_role("option", name=re.compile(rf"^\s*{re.escape(value)}\s*$", re.I))
        try:
            await opt.first.wait_for(state="visible", timeout=4000)
            await opt.first.click()
            return True
        except PlaywrightError:
            pass
        loose = self.page.get_by_role("option", name=re.compile(re.escape(value), re.I))
        if await loose.count() == 1:
            await loose.first.click()
            return True
        await loc.press("Enter")
        return False

    async def screenshot(self, path: Path) -> Path | None:
        """Saved locally for your review only. Never sent to a model."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            await self.page.screenshot(path=str(path), full_page=True)
            return path
        except PlaywrightError:
            return None


# --------------------------------------------------------------------------------------
# Submission guard: the ONLY place a final submit click happens
# --------------------------------------------------------------------------------------
class SubmissionRefused(RuntimeError):
    pass


class SubmitGuard:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def submit(self, button: Locator, *, approved: bool) -> None:
        if self.settings.dry_run:
            raise SubmissionRefused("dry-run mode: submission disabled")
        if not approved:
            raise SubmissionRefused("submission not approved")
        await button.click()
