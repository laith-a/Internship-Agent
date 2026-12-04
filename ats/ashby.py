"""Ashby (jobs.ashbyhq.com/{company}/{posting uuid}).

Selector provenance: Ashby's hosted job board is a React app whose application tab lives at
/{company}/{uuid}/application. System fields use ids/names _systemfield_name, _systemfield_email,
_systemfield_resume; question containers carry the class ashby-application-form-field-entry and
titles ashby-application-form-question-title (required = a "_required_..." class, the asterisk is
drawn with CSS so it is not in the text). Yes/No questions are two <button>s ("Yes"/"No") rather
than inputs, so this handler extracts them as RADIO-like fields and fills them by clicking.
All of this follows the public markup and needs validation on live postings in dry-run mode.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

from playwright.async_api import Error as PlaywrightError, Locator

from agents.router import ResolveResult
from ats.base import AppContext, ApplicationHandler, display_value
from core.models import FieldKind, FormField
from core.urls import host_of

ASHBY_HOST = re.compile(r"(^|\.)ashbyhq\.com$")
POSTING_PATH = re.compile(r"^/([^/]+)/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/?$", re.I)
SUBMIT_RE = re.compile(r"^\s*submit( application)?\s*$", re.I)
YN_PREFIX = "ashyn"

# Finds Yes/No button pairs, tags them (container: data-ia-ref=<ref>, buttons: <ref>_0 / <ref>_1).
YESNO_JS = r"""
(prefix) => {
  const txt = (el) => (el ? (el.innerText || el.textContent || "") : "").replace(/\s+/g, " ").trim();
  const visible = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const out = [];
  let n = 0;
  const seen = new Set();
  for (const yes of document.querySelectorAll("button")) {
    if (!/^yes$/i.test(txt(yes)) || !visible(yes)) continue;
    const group = yes.parentElement;
    if (!group || seen.has(group)) continue;
    const buttons = [...group.querySelectorAll(":scope > button, :scope > * > button")];
    const no = buttons.find((b) => /^no$/i.test(txt(b)));
    if (!no || buttons.length !== 2) continue;
    seen.add(group);
    const box = group.closest(".ashby-application-form-field-entry, fieldset, [class*='fieldEntry'], [class*='question']") || group.parentElement;
    const title = box.querySelector(".ashby-application-form-question-title, label, legend");
    let label = txt(title);
    const required = /\*\s*$/.test(label) || !!(title && /required/i.test(title.className)) ||
                     !!box.querySelector("[aria-required='true'], [required]");
    if (!label) label = txt(box).replace(/\s*Yes\s*No\s*$/i, "");
    const isOn = (b) => b.getAttribute("aria-pressed") === "true" || /\b(active|selected|_active|_selected)/i.test(b.className);
    const ref = prefix + "ashyn" + (n++);
    group.setAttribute("data-ia-ref", ref);
    yes.setAttribute("data-ia-ref", ref + "_0");
    no.setAttribute("data-ia-ref", ref + "_1");
    out.push({ ref, label, required, current: isOn(yes) ? "Yes" : isOn(no) ? "No" : "" });
  }
  return out;
}
"""  # keep "ashyn" in sync with YN_PREFIX


def application_url(url: str) -> str:
    """jobs.ashbyhq.com/{co}/{uuid} -> …/{uuid}/application. Other hosts/paths are unchanged."""
    if not ASHBY_HOST.search(host_of(url)):
        return url
    u = urlparse(url)
    m = POSTING_PATH.match(u.path)
    if not m:
        return url
    return urlunparse(u._replace(path=f"/{m.group(1)}/{m.group(2)}/application"))


def is_yes_no(f: FormField) -> bool:
    return f.ref.split("_", 1)[-1].startswith(YN_PREFIX)


class AshbyHandler(ApplicationHandler):
    name = "ashby"
    url_patterns = (r"(^|\.)ashbyhq\.com$",)

    async def open(self, ctx: AppContext) -> None:
        await ctx.page.goto(application_url(ctx.job.target_url))

    async def extract(self, ctx: AppContext) -> list[FormField]:
        fields = await super().extract(ctx)
        for i, frame in enumerate(ctx.page.frames()):
            try:
                raw = await frame.evaluate(YESNO_JS, f"{i}_")
            except PlaywrightError:
                continue
            for d in raw:
                fields.append(FormField(ref=d["ref"], label=re.sub(r"\s+", " ", d["label"]).strip()[:300],
                                        kind=FieldKind.RADIO, required=bool(d["required"]), options=["Yes", "No"],
                                        name=d["ref"], current_value=d["current"], frame=i))
        return fields

    async def _click_yes_no(self, ctx: AppContext, f: FormField, value: str) -> bool:
        idx = 0 if str(value).strip().lower() in ("yes", "true") else 1 if str(value).strip().lower() in ("no", "false") else -1
        if idx < 0:
            return False
        btn = ctx.page.group_member(f, idx)
        try:
            await btn.click()
            pressed = await btn.get_attribute("aria-pressed")
            cls = await btn.get_attribute("class") or ""
            return pressed == "true" or bool(re.search(r"active|selected", cls, re.I)) or pressed is None
        except PlaywrightError:
            return False

    async def fill_fields(self, ctx: AppContext, fields: list[FormField], res: ResolveResult) -> list[FormField]:
        failed: list[FormField] = []
        for f in fields:  # one at a time to keep the page order
            if not is_yes_no(f):
                failed += await super().fill_fields(ctx, [f], res)
                continue
            a = res.answers.get(f.ref)
            if a is None:
                continue
            ok = f.current_value == str(a.value) or await self._click_yes_no(ctx, f, str(a.value))
            ctx.filled.append({"label": f.label or f.name, "value": display_value(a.value, f.kind),
                               "source": str(a.source), "ok": ok})
            if not ok and f.required:
                failed.append(f)
        return failed

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        cands = ctx.page.page.locator(
            "button.ashby-application-form-submit-button:visible, form button[type='submit']:visible")
        try:
            for i in range(min(await cands.count(), 10)):
                b = cands.nth(i)
                if SUBMIT_RE.match((await b.inner_text(timeout=1000)).strip()):
                    return b
        except PlaywrightError:
            pass
        return await super().find_submit(ctx)
