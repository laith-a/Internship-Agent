"""iCIMS (careers-{company}.icims.com/jobs/{id}/{slug}/job).

The portal page wraps the job and the whole application in iframe#icims_content_iframe (loaded with
?in_iframe=1). PageAdapter.extract_fields already walks frames and FormField.frame keeps the frame
index, so filling works as-is; this handler adds the frame-aware parts the base cannot see:

* the "Apply for this job online" control is an <a> inside the iframe;
* the email gate (email + usually a privacy-policy checkbox, then "Next") is routed like a form
  step, so the consent checkbox goes to you as a legal certification;
* existing accounts are asked for a password inside the iframe: credentials come only from
  core.credentials.get_site_credentials (ICIMS_EMAIL/ICIMS_PASSWORD or SITE_<DOMAIN>_*), else
  NEEDS_HUMAN;
* submit buttons and the confirmation text are looked up inside the iframe.

Selector provenance: iCIMS_ApplyOnlineButton, #enterEmailSubmitButton, iCIMS_RequiredField and the
iframe id follow iCIMS's public portal markup, which differs between portal versions and custom
skins. Validate each new portal in dry-run mode. Known gap: PageState (captcha/MFA/login) only reads
the top-level page, so challenges inside the iframe are only caught by the checks here.
"""

from __future__ import annotations

import asyncio
import re

from playwright.async_api import Error as PlaywrightError, Frame, Locator

from agents.browser import CONFIRM_TEXT, PAGE_TEXT_JS
from ats.base import AppContext, ApplicationHandler, HandlerResult, Outcome
from core.credentials import get_site_credentials
from core.urls import host_of

APPLY_LINK = ("a.iCIMS_ApplyOnlineButton, a[title*='Apply for this job' i], a:text-matches('^\\s*apply (for this job )?online\\s*$', 'i'), "
              "a:text-matches('^\\s*apply( now| for this job)?\\s*$', 'i')")
SUBMIT_RE = re.compile(r"^\s*(submit( application| my application)?|finish|complete application)\s*$", re.I)
LOGIN_BTN = re.compile(r"^\s*(log ?in|sign ?in|continue|next)\s*$", re.I)


class ICIMSHandler(ApplicationHandler):
    name = "icims"
    url_patterns = (r"(^|\.)icims\.com$",)

    # ------------------------------------------------------------------ frames
    async def content_frame(self, ctx: AppContext) -> tuple[int, Frame]:
        frames = ctx.page.frames()
        for i, fr in enumerate(frames[1:], start=1):
            try:
                el = await fr.frame_element()
                if (await el.get_attribute("id")) == "icims_content_iframe":
                    return i, fr
            except PlaywrightError:
                continue
        for i, fr in enumerate(frames):
            if "in_iframe=1" in (fr.url or ""):
                return i, fr
        return 0, ctx.page.page.main_frame

    @staticmethod
    async def _first_visible(frame: Frame, selector: str) -> Locator | None:
        loc = frame.locator(f"{selector} >> visible=true")
        try:
            return loc.first if await loc.count() else None
        except PlaywrightError:
            return None

    async def _button(self, frame: Frame, pattern: re.Pattern[str]) -> Locator | None:
        cands = frame.locator("button:visible, input[type='submit']:visible, input[type='button']:visible, a.iCIMS_PrimaryButton:visible")
        try:
            n = await cands.count()
        except PlaywrightError:
            return None
        for i in range(min(n, 40)):
            b = cands.nth(i)
            try:
                txt = (await b.inner_text(timeout=1000)).strip() or (await b.get_attribute("value") or "")
            except PlaywrightError:
                continue
            if pattern.match(txt.strip()):
                return b
        return None

    async def _click_in_frame(self, ctx: AppContext, frame: Frame, target: Locator) -> None:
        """Click and wait for the iframe to navigate (or settle, for same-document updates)."""
        before = frame.url
        await target.click()
        for _ in range(20):  # up to ~2 s for a navigation to start
            if frame.url != before:
                break
            await asyncio.sleep(0.1)
        await self._after_frame_click(ctx, frame)

    async def _after_frame_click(self, ctx: AppContext, frame: Frame) -> None:
        try:
            await frame.wait_for_load_state("domcontentloaded", timeout=5000)
        except PlaywrightError:
            pass
        await ctx.page.settle()

    # ------------------------------------------------------------------ hooks
    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        idx, frame = await self.content_frame(ctx)
        if not await self._has_application_fields(ctx):
            link = await self._first_visible(frame, APPLY_LINK)
            if link is not None:
                await self._click_in_frame(ctx, frame, link)
            elif await ctx.page.click_text(r"^\s*apply( for this job)?( online| now)?\s*$"):
                await ctx.page.settle()
            idx, frame = await self.content_frame(ctx)
        r = await self._email_gate(ctx, idx, frame)
        if r:
            return r
        idx, frame = await self.content_frame(ctx)
        return await self._frame_login(ctx, frame)

    async def _email_gate(self, ctx: AppContext, idx: int, frame: Frame) -> HandlerResult | None:
        """Email-first gate: route its fields (email from profile; consent -> you), then press Next."""
        email = await self._first_visible(frame, "input[type='email'], input#email, input[name='loginName']")
        if email is None:
            return None
        if await self._first_visible(frame, "input[type='file']") or await self._first_visible(frame, "input[type='password']"):
            return None
        fields = [f for f in await self.extract(ctx) if f.frame == idx]
        res = await ctx.router.resolve(fields, ctx.job, resume=ctx.resume, cover_letter=ctx.cover_letter)
        if res.pending:
            new = ctx.router.record_pending(ctx.job, res.pending)
            labels = "; ".join(q.field.label[:60] for q in res.pending[:5])
            return HandlerResult(Outcome.NEEDS_INPUT, f"{len(res.pending)} question(s) need you ({new} new): {labels}")
        failed = await self.fill_fields(ctx, fields, res)
        if failed:
            return HandlerResult(Outcome.RETRY, "could not fill: " + "; ".join(f.label[:50] for f in failed[:5]))
        nxt = await self._first_visible(frame, "#enterEmailSubmitButton") or await self._button(frame, re.compile(r"^\s*(next|continue)\s*$", re.I))
        if nxt is None:
            return HandlerResult(Outcome.FAILED, "iCIMS email gate: no Next button found")
        await self._click_in_frame(ctx, frame, nxt)
        ctx.log("step", "iCIMS email gate passed")
        return None

    async def _frame_login(self, ctx: AppContext, frame: Frame) -> HandlerResult | None:
        pw = await self._first_visible(frame, "input[type='password']")
        if pw is None:
            return await self.handle_login(ctx)  # top-level login (rare on iCIMS)
        host = host_of(frame.url or "") or host_of(ctx.page.page.url)
        creds = get_site_credentials(host) or get_site_credentials(host_of(ctx.page.page.url))
        if not creds:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"iCIMS account login required on {host}: add ICIMS_EMAIL/ICIMS_PASSWORD "
                                 "or SITE_<DOMAIN>_* credentials to .env, or sign in manually")
        user, secret = creds
        try:  # typed by code only; never logged or shown to a model
            email = await self._first_visible(frame, "input[type='email'], input#email, input[name='loginName']")
            if email is not None and not await email.input_value():
                await email.fill(user)
            await pw.fill(secret)
            btn = await self._button(frame, LOGIN_BTN)
            if btn is not None:
                await self._click_in_frame(ctx, frame, btn)
            else:
                await pw.press("Enter")
                await self._after_frame_click(ctx, frame)
        except PlaywrightError as e:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"automatic iCIMS login failed ({type(e).__name__}); please sign in manually")
        _, frame = await self.content_frame(ctx)
        if await self._first_visible(frame, "input[type='password']"):
            return HandlerResult(Outcome.NEEDS_HUMAN, "iCIMS login did not succeed; please sign in manually")
        ctx.log("login", "signed in to iCIMS with stored credentials")
        return None

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        _, frame = await self.content_frame(ctx)
        btn = await self._button(frame, SUBMIT_RE)
        return btn if btn is not None else await super().find_submit(ctx)

    async def next_page(self, ctx: AppContext) -> bool:
        _, frame = await self.content_frame(ctx)
        btn = await self._button(frame, re.compile(r"^\s*(next|continue|save (and|&) continue)\s*$", re.I))
        if btn is None:
            return await super().next_page(ctx)
        await self._click_in_frame(ctx, frame, btn)
        return True

    async def after_submit(self, ctx: AppContext) -> HandlerResult:
        # The confirmation renders inside the iframe, which PageState does not read.
        for _ in range(6):
            await asyncio.sleep(1.5)
            for fr in ctx.page.frames():
                try:
                    text = await fr.evaluate(PAGE_TEXT_JS, 8000)
                except PlaywrightError:
                    continue
                if CONFIRM_TEXT.search(text or ""):
                    return HandlerResult(Outcome.SUBMITTED, "confirmation detected in iCIMS frame")
        return await super().after_submit(ctx)
