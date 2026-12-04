"""Workday ({tenant}.wd{N}.myworkdayjobs.com, also myworkdaysite.com).

Flow: job page "Apply" (data-automation-id=adventureButton) -> "Apply Manually" (applyManually) ->
account gate (Create Account / Sign In) -> My Information -> My Experience -> Application Questions
-> Voluntary Disclosures -> Self Identify -> Review ("Submit").

Rules this handler keeps:
* Accounts are never created. Credentials come only from core.credentials.get_site_credentials
  (WORKDAY_EMAIL / WORKDAY_PASSWORD or SITE_<DOMAIN>_*). No credentials -> NEEDS_HUMAN.
* Dropdowns are <button aria-haspopup="listbox">; their role=option items exist only in a popup
  while open. They are extracted as COMBOBOX fields: the popup is opened to read the options and
  closed with Escape (nothing is selected during extraction).
* Terms / consent checkboxes are routed like any other field: the router classifies them as legal
  certifications and asks you; this handler never ticks them on its own.

Selector provenance: data-automation-id values (adventureButton, applyManually, signInLink,
email, password, signInSubmitButton, legalNameSection_firstName, phone-number,
file-upload-input-ref, bottom-navigation-next-button, ...) follow Workday's public markup, which
varies by tenant and release. Validate new tenants in dry-run mode and check the screenshots.
"""

from __future__ import annotations

import logging
import re

from playwright.async_api import Error as PlaywrightError, Locator, Page

from agents.router import ResolveResult
from ats.base import AppContext, ApplicationHandler, HandlerResult, Outcome, display_value
from ats.greenhouse import read_listbox_options
from core import field_rules as fr
from core.credentials import get_site_credentials
from core.models import FieldKind, FormField
from core.urls import host_of

log = logging.getLogger(__name__)

DD_PREFIX = "wddd"
A = lambda aid: f'[data-automation-id="{aid}"]'  # noqa: E731
NEXT_BTN = A("bottom-navigation-next-button")
SUBMIT_RE = re.compile(r"^\s*submit( application)?\s*$", re.I)

# Tag listbox buttons: data-ia-ref=<prefix>wdddN. Returns label/required/current for each.
DROPDOWN_JS = r"""
(prefix) => {
  const txt = (el) => (el ? (el.innerText || el.textContent || "") : "").replace(/\s+/g, " ").trim();
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
                            return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none"; };
  const out = [];
  let n = 0;
  for (const b of document.querySelectorAll('button[aria-haspopup="listbox"]')) {
    if (!visible(b) || b.disabled) continue;
    let label = "";
    const lb = b.getAttribute("aria-labelledby");
    if (lb) label = lb.split(/\s+/).map((id) => txt(document.getElementById(id))).join(" ").trim();
    if (!label && b.id) { const l = document.querySelector('label[for="' + CSS.escape(b.id) + '"]'); label = txt(l); }
    if (!label) {
      const box = b.closest('[data-automation-id^="formField"]');
      const l = box && box.querySelector("label, legend"); label = txt(l);
    }
    if (!label) label = (b.getAttribute("aria-label") || "").replace(/\s*(select one|required)\s*/gi, " ").trim();
    const current = txt(b);
    const ref = prefix + "wddd" + (n++);
    b.setAttribute("data-ia-ref", ref);
    out.push({ ref, label, required: b.getAttribute("aria-required") === "true" || /\*\s*$/.test(label),
               current: /^select one$/i.test(current) ? "" : current, name: b.getAttribute("data-automation-id") || b.name || b.id || "" });
  }
  return out;
}
"""  # keep "wddd" in sync with DD_PREFIX

# Heading of the section a file input lives in ("Resume/CV", "Cover Letter", ...).
FILE_SECTION_JS = r"""
(el) => {
  const box = el.closest('[data-automation-id*="esume" i], [data-automation-id*="ttachment" i], [role="group"], section');
  const h = box && box.querySelector("h2, h3, h4, legend, label");
  return h ? (h.innerText || h.textContent || "").replace(/\s+/g, " ").trim() : "";
}
"""


CLEAR_REFS_JS = "() => document.querySelectorAll('[data-ia-ref]').forEach((e) => e.removeAttribute('data-ia-ref'))"


def is_dropdown(f: FormField) -> bool:
    return f.ref.split("_", 1)[-1].startswith(DD_PREFIX)


class WorkdayHandler(ApplicationHandler):
    name = "workday"
    max_steps = 12
    url_patterns = (r"(^|\.)myworkdayjobs\.com$", r"(^|\.)myworkdaysite\.com$")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    async def _visible(page: Page, selector: str) -> Locator | None:
        loc = page.locator(f"{selector} >> visible=true")
        try:
            return loc.first if await loc.count() else None
        except PlaywrightError:
            return None

    async def _click(self, ctx: AppContext, selector: str) -> bool:
        el = await self._visible(ctx.page.page, selector)
        if el is None:
            return False
        await el.click()
        await ctx.page.settle()
        return True

    # ------------------------------------------------------------------ hooks
    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        page = ctx.page.page
        if not await self._click(ctx, A("adventureButton")):
            await ctx.page.click_text(r"^\s*apply\s*$")
        # Prefer manual entry: it is deterministic (resume parsing would prefill unknown values).
        if not await self._click(ctx, A("applyManually")):
            await ctx.page.click_text(r"^\s*apply manually\s*$")
        # Account gate. Workday often lands on "Create Account": switch to "Sign In", never create.
        if await self._visible(page, A("createAccountSubmitButton")) and not await self._visible(page, A("signInSubmitButton")):
            if not await self._click(ctx, A("signInLink")):
                await ctx.page.click_text(r"^\s*sign in\s*$")
        return await self.handle_login(ctx)

    async def handle_login(self, ctx: AppContext) -> HandlerResult | None:
        page = ctx.page.page
        pw = await self._visible(page, f'input[type="password"]{A("password")}, input[type="password"]')
        if pw is None:
            return None
        host = host_of(page.url)
        if await self._visible(page, A("createAccountSubmitButton")) and not await self._visible(page, A("signInSubmitButton")):
            return HandlerResult(Outcome.NEEDS_HUMAN, f"Workday on {host} only offers account creation; "
                                 "accounts are never created automatically. Create it yourself, then add credentials.")
        creds = get_site_credentials(host)
        if not creds:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"Workday sign-in required on {host}: add WORKDAY_EMAIL/WORKDAY_PASSWORD "
                                 f"to .env or run `uv run main.py login {page.url}` (accounts are never created automatically)")
        email = await self._visible(page, f'input{A("email")}, input[type="email"], input[autocomplete="username"]')
        if email is None:
            return await super().handle_login(ctx)
        user, secret = creds
        try:  # typed by code only; never logged or shown to a model
            await email.fill(user)
            await pw.fill(secret)
            btn = await self._visible(page, A("signInSubmitButton"))
            if btn is not None:
                # Live Workday sometimes overlays the button with a click_filter div; force the click.
                await btn.click(force=True)
            else:
                await pw.press("Enter")
        except PlaywrightError as e:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"automatic Workday sign-in failed ({type(e).__name__}); please sign in manually")
        await ctx.page.settle(8000)
        st = await ctx.page.state()
        if st.mfa or st.captcha:
            r = await self.wait_for_human(ctx, "MFA during login" if st.mfa else "CAPTCHA during login")
            if r:
                return r
        if await self._visible(page, 'input[type="password"]'):
            return HandlerResult(Outcome.NEEDS_HUMAN, "Workday sign-in did not succeed; please sign in manually")
        ctx.log("login", "signed in to Workday with stored credentials")
        return None

    async def extract(self, ctx: AppContext) -> list[FormField]:
        # Workday is a single-page app: earlier steps stay in the DOM (hidden) with their old
        # data-ia-ref tags, which would collide with this step's refs. Clear them first.
        for frame in ctx.page.frames():
            try:
                await frame.evaluate(CLEAR_REFS_JS)
            except PlaywrightError:
                pass
        fields = await super().extract(ctx)
        for f in fields:
            if f.kind == FieldKind.FILE and fr.classify_label(f) is None:
                try:
                    heading = await ctx.page.locator(f).evaluate(FILE_SECTION_JS)
                except PlaywrightError:
                    heading = ""
                if heading:
                    f.label = heading
        page = ctx.page.page
        try:
            raw = await page.main_frame.evaluate(DROPDOWN_JS, "0_")
        except PlaywrightError:
            raw = []
        for d in raw:
            f = FormField(ref=d["ref"], label=re.sub(r"\s+", " ", d["label"]).strip()[:300], kind=FieldKind.COMBOBOX,
                          required=bool(d["required"]), name=d["name"], current_value=d["current"], frame=0)
            f.options = await read_listbox_options(page, ctx.page.locator(f))
            fields.append(f)
        return fields

    async def _select_dropdown(self, ctx: AppContext, f: FormField, value: str) -> bool:
        btn = ctx.page.locator(f)
        page = ctx.page.page
        try:
            await btn.click()
            opt = page.locator('[role="option"]:visible').filter(
                has_text=re.compile(rf"^\s*{re.escape(value)}\s*$", re.I))
            await opt.first.wait_for(state="visible", timeout=4000)
            await opt.first.click()
            await page.wait_for_timeout(100)
            return (await btn.inner_text()).strip().lower() == value.strip().lower()
        except PlaywrightError as e:
            log.info("workday dropdown %r failed: %s", f.label, str(e).splitlines()[0])
            try:
                await page.keyboard.press("Escape")
            except PlaywrightError:
                pass
            return False

    async def fill_fields(self, ctx: AppContext, fields: list[FormField], res: ResolveResult) -> list[FormField]:
        failed: list[FormField] = []
        for f in fields:  # one at a time to keep the page order
            if not is_dropdown(f):
                failed += await super().fill_fields(ctx, [f], res)
                continue
            a = res.answers.get(f.ref)
            if a is None:
                continue
            ok = f.current_value.lower() == str(a.value).lower() or await self._select_dropdown(ctx, f, str(a.value))
            ctx.filled.append({"label": f.label or f.name, "value": display_value(a.value, f.kind),
                               "source": str(a.source), "ok": ok})
            if not ok and f.required:
                failed.append(f)
        return failed

    async def _footer_button(self, ctx: AppContext) -> Locator | None:
        return await self._visible(ctx.page.page, NEXT_BTN)

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        # Only the Review page's footer button reads "Submit"; never the job page's "Apply".
        btn = await self._footer_button(ctx)
        if btn is not None:
            try:
                if SUBMIT_RE.match((await btn.inner_text()).strip()):
                    return btn
            except PlaywrightError:
                pass
            return None
        return await self._visible(ctx.page.page, A("pageFooterSubmitButton"))

    async def next_page(self, ctx: AppContext) -> bool:
        btn = await self._footer_button(ctx)
        if btn is None:
            return await super().next_page(ctx)
        header = ctx.page.page.locator(A("pageHeader"))
        try:
            before = (await header.first.inner_text(timeout=1000)) if await header.count() else ""
        except PlaywrightError:
            before = ""
        await btn.click()
        await ctx.page.settle()
        # SPA: the URL does not change between steps, so report a step that did not advance as errors.
        try:
            after = (await header.first.inner_text(timeout=1000)) if await header.count() else ""
        except PlaywrightError:
            after = ""
        if before and after == before:
            errs = await ctx.page.validation_errors()
            ctx.log("step_blocked", f"Workday stayed on '{before}': {'; '.join(errs[:3])}")
        return True
