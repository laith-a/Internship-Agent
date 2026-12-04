"""SmartRecruiters (jobs.smartrecruiters.com/{company}/{id}-{slug}).

The posting page has an "I'm interested" link (often with a typographic apostrophe) that opens the
one-click apply form (oneclick-ui). That form is built from web components with OPEN shadow roots;
PageAdapter.extract_fields pierces open shadow roots and Playwright CSS locators pierce them too, so
filling needs no special code. This handler adds: reaching the form, and a submit lookup that does
not confuse "I'm interested"/"Apply" with the final submit.

Selector provenance: a.js-oneclick / the "I'm interested" text and the spl-* component structure
follow SmartRecruiters' public pages but are not guaranteed; validate in dry-run mode. Closed shadow
roots (if a tenant uses them) are NOT readable by the extractor. Location typeaheads (options only
appear after typing) are not supported yet.
"""

from __future__ import annotations

import re

from playwright.async_api import Error as PlaywrightError, Locator

from ats.base import AppContext, ApplicationHandler, HandlerResult

# \W? instead of a quote class: Playwright's regex serialization chokes on quote/backtick literals.
INTERESTED = re.compile(r"^\s*(i\W?m interested|apply now|apply for this job|apply)\s*$", re.I)
SUBMIT_RE = re.compile(r"^\s*(submit( application)?|send( application)?)\s*$", re.I)


class SmartRecruitersHandler(ApplicationHandler):
    name = "smartrecruiters"
    url_patterns = (r"(^|\.)smartrecruiters\.com$",)

    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        if not await self._has_application_fields(ctx):
            page = ctx.page.page
            link = page.locator("a.js-oneclick:visible, a:visible, button:visible").filter(has_text=INTERESTED)
            try:
                if await link.count():
                    before = page.url
                    await link.first.click()
                    for _ in range(30):  # the one-click form is a new page load (or a same-tab SPA route)
                        if page.url != before:
                            break
                        await page.wait_for_timeout(100)
                    await page.wait_for_load_state("domcontentloaded")
                    await ctx.page.settle()
            except PlaywrightError:
                pass
            if not await self._has_application_fields(ctx):
                return await super().prepare(ctx)
        return await self.handle_login(ctx)

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        # CSS locators pierce open shadow roots, so this also finds <button>s inside spl-button.
        cands = ctx.page.page.locator("form button:visible, form input[type='submit']:visible, button[type='submit']:visible")
        try:
            for i in range(min(await cands.count(), 30)):
                b = cands.nth(i)
                txt = (await b.inner_text(timeout=1000)).strip() or (await b.get_attribute("value") or "")
                if SUBMIT_RE.match(txt):
                    return b
        except PlaywrightError:
            pass
        return None
