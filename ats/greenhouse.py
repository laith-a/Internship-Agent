"""Greenhouse (job-boards.greenhouse.io, legacy boards.greenhouse.io, ?gh_jid= embeds).

Selector provenance: everything below follows Greenhouse's publicly visible DOM conventions
(#application-form / #application_form, #first_name, question_XXXX ids, react-select comboboxes
with role=combobox inputs and role=option menu items, a visually hidden resume <input type=file>
behind an "Attach" button). They have NOT been validated against every board variant: run new
boards in dry-run mode first and check the screenshot in logs/.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import parse_qs, urlencode, urlparse

from playwright.async_api import Error as PlaywrightError, Frame, Locator, Page

from ats.base import AppContext, ApplicationHandler
from core.models import FieldKind, FormField
from core.urls import host_of

log = logging.getLogger(__name__)

GH_HOST = re.compile(r"(^|\.)greenhouse\.io$")
EMBED_BASE = "https://job-boards.greenhouse.io/embed/job_app"
SUBMIT_RE = re.compile(r"^\s*submit( application| my application)?\s*$", re.I)


# --------------------------------------------------------------------------------------
# Shared helper (also used by the Workday handler). Candidate to move into ats/base.py.
# --------------------------------------------------------------------------------------
async def read_listbox_options(scope: Page | Frame, opener: Locator, *, timeout_ms: int = 1500) -> list[str]:
    """Open a custom dropdown, read the visible role=option texts, close it again with Escape.

    Custom dropdowns (react-select, Workday listboxes) render their options only while open, so the
    router could not otherwise map profile values onto them. Never selects anything.
    """
    options: list[str] = []
    try:
        await opener.click(timeout=3000)
        opts = scope.locator('[role="option"]:visible')
        try:
            await opts.first.wait_for(state="visible", timeout=timeout_ms)
        except PlaywrightError:
            return []
        for t in await opts.all_inner_texts():
            t = re.sub(r"\s+", " ", t).strip()
            if t and t not in options:
                options.append(t)
    except PlaywrightError as e:
        log.debug("could not read listbox options: %s", str(e).splitlines()[0])
    finally:
        try:
            await opener.press("Escape", timeout=1000)
        except PlaywrightError:
            try:
                await scope.locator("body").press("Escape", timeout=1000)
            except PlaywrightError:
                pass
    return options[:200]


async def frame_of(ctx: AppContext, f: FormField) -> Page | Frame:
    frames = ctx.page.frames()
    return frames[f.frame] if f.frame < len(frames) else ctx.page.page.main_frame


def board_token_from_sources(sources: list[str]) -> str | None:
    """Find the Greenhouse board token in embed script/iframe URLs (…?for=<token>) or board links."""
    for src in sources:
        if not src or "greenhouse.io" not in src:
            continue
        q = parse_qs(urlparse(src).query)
        if q.get("for"):
            return q["for"][0]
        m = re.search(r"(?:job-)?boards(?:-api)?\.greenhouse\.io/(?:embed/)?(?!embed\b)([A-Za-z0-9_-]+)(?:/|$)", src)
        if m and m.group(1) not in ("embed", "v1"):
            return m.group(1)
    return None


def embed_job_app_url(page_url: str, board_token: str | None) -> str | None:
    """Rewrite a company page carrying ?gh_jid=<id> to the hosted application form.

    Returns None for greenhouse.io URLs (already on the board), when there is no gh_jid, or when the
    board token is unknown (then we stay on the company page; its embed iframe is walked by
    PageAdapter.extract_fields anyway).
    """
    if GH_HOST.search(host_of(page_url)):
        return None
    jid = parse_qs(urlparse(page_url).query).get("gh_jid", [None])[0]
    if not jid or not re.fullmatch(r"\d+", jid) or not board_token:
        return None
    return f"{EMBED_BASE}?{urlencode({'for': board_token, 'token': jid})}"


class GreenhouseHandler(ApplicationHandler):
    name = "greenhouse"
    url_patterns = (r"(^|\.)greenhouse\.io$", r"[?&]gh_jid=\d+")
    form_selector = "#application-form, #application_form, form[action*='greenhouse']"

    async def open(self, ctx: AppContext) -> None:
        await ctx.page.goto(ctx.job.target_url)
        url = ctx.page.page.url
        if GH_HOST.search(host_of(url)) or "gh_jid=" not in url:
            return
        # Company career page embedding Greenhouse: look for the board token in the embed markup.
        try:
            sources = await ctx.page.page.evaluate(
                """() => [...document.querySelectorAll('script[src], iframe[src], a[href]')]
                      .map(e => e.src || e.href || '').filter(s => s.includes('greenhouse.io')).slice(0, 50)""")
        except PlaywrightError:
            sources = []
        sources += [fr.url for fr in ctx.page.frames()[1:]]
        target = embed_job_app_url(url, board_token_from_sources(sources))
        if target:
            ctx.log("navigate", f"greenhouse embed -> {target}")
            await ctx.page.goto(target)

    async def extract(self, ctx: AppContext) -> list[FormField]:
        fields = await super().extract(ctx)
        # react-select comboboxes only render options while open: read them so the router can map
        # profile values ("Yes", "United States"...) onto exact option labels.
        for f in fields:
            if f.kind == FieldKind.COMBOBOX and not f.options:
                f.options = await read_listbox_options(await frame_of(ctx, f), ctx.page.locator(f))
        return fields

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        # Scope to the application form: job-boards pages also carry an "Apply" button at the top
        # (it only scrolls to the form) which the generic SUBMIT_TEXT would match first.
        for frame in ctx.page.frames():
            cands = frame.locator(
                f":is({self.form_selector}) :is(button, input[type='submit']):visible")
            try:
                n = await cands.count()
            except PlaywrightError:
                continue
            for i in range(min(n, 30)):
                b = cands.nth(i)
                try:
                    txt = (await b.inner_text(timeout=1000)).strip() or (await b.get_attribute("value") or "")
                except PlaywrightError:
                    continue
                if SUBMIT_RE.match(txt):
                    return b
        return await super().find_submit(ctx)
