"""Lever (jobs.lever.co/{company}/{posting uuid}).

Selector provenance: Lever's hosted application at /{company}/{uuid}/apply uses plain form inputs
named name / email / phone / org / urls[LinkedIn] / urls[GitHub] / urls[Portfolio] / resume,
custom question cards named cards[<uuid>][fieldN], and eeo[gender|race|veteran] selects. The
"Apply for this job" control is an <a class="postings-btn"> link (not a <button>). These follow the
publicly visible markup but need validation on live postings in dry-run mode. hCaptcha (when it
shows a challenge) is detected by the base workflow through PageState.captcha.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

from playwright.async_api import Error as PlaywrightError, Locator

from ats.base import AppContext, ApplicationHandler, HandlerResult
from core.urls import host_of

LEVER_HOST = re.compile(r"(^|\.)lever\.co$")
POSTING_PATH = re.compile(r"^/([^/]+)/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/?$", re.I)
SUBMIT_RE = re.compile(r"^\s*submit( application| your application)?\s*$", re.I)


def apply_url(url: str) -> str:
    """jobs.lever.co/{co}/{uuid} -> jobs.lever.co/{co}/{uuid}/apply. Other hosts/paths are unchanged."""
    u = urlparse(url)
    if not LEVER_HOST.search(host_of(url)):
        return url
    m = POSTING_PATH.match(u.path)
    if not m:
        return url
    return urlunparse(u._replace(path=f"/{m.group(1)}/{m.group(2)}/apply"))


class LeverHandler(ApplicationHandler):
    name = "lever"
    url_patterns = (r"(^|\.)lever\.co$",)

    async def open(self, ctx: AppContext) -> None:
        await ctx.page.goto(apply_url(ctx.job.target_url))

    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        if not await self._has_application_fields(ctx):
            link = ctx.page.page.locator(
                "a.postings-btn:visible, a[href$='/apply']:visible, a[href$='/apply/']:visible").filter(
                has_text=re.compile(r"apply", re.I))
            try:
                if await link.count():
                    await link.first.click()
                    await ctx.page.settle()
            except PlaywrightError:
                pass
            if not await self._has_application_fields(ctx):
                return await super().prepare(ctx)  # generic Apply-button fallback + login
        return await self.handle_login(ctx)

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        cands = ctx.page.page.locator("#btn-submit:visible, form :is(button, input[type='submit']):visible")
        try:
            n = await cands.count()
            for i in range(min(n, 30)):
                b = cands.nth(i)
                txt = (await b.inner_text(timeout=1000)).strip() or (await b.get_attribute("value") or "")
                if SUBMIT_RE.match(txt):
                    return b
        except PlaywrightError:
            pass
        return await super().find_submit(ctx)
