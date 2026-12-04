"""Application handler base class and the shared workflow.

A handler customizes four hooks: `open` (reach the form), `prepare` (Apply buttons, login),
`extract` (fields on the current step) and `next_page` (multi-step forms). `run` does the rest:

    open -> [per step: check page state -> extract -> route answers -> fill -> next] -> review payload
         -> dry-run stop | approval request | guarded submit -> confirmation check

Nothing is submitted unless dry_run is false AND (approval mode allows it OR you approved exactly
the answers being submitted: the payload hash must match).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Awaitable, Callable

from playwright.async_api import Locator

from agents.browser import PageAdapter, SubmissionRefused, SubmitGuard
from agents.router import ResolveResult, Router
from core.config import Settings
from core.credentials import get_site_credentials
from core.interfaces import CloudWriter, LocalModel
from core.models import AnswerSource, FieldKind, FormField, QuestionCategory
from core.profile import Profile
from core.urls import host_of
from services.database import Database, Job

log = logging.getLogger(__name__)


class Outcome(StrEnum):
    SUBMITTED = "submitted"
    DRY_RUN = "dry_run"
    NEEDS_INPUT = "needs_input"
    NEEDS_APPROVAL = "needs_approval"
    NEEDS_HUMAN = "needs_human"  # MFA / CAPTCHA / login
    RETRY = "retry"  # transient failure
    FAILED = "failed"
    CLOSED = "closed"  # posting no longer open
    SKIPPED = "skipped"


@dataclass
class HandlerResult:
    outcome: Outcome
    message: str = ""
    payload: dict[str, Any] | None = None


@dataclass
class AppContext:
    settings: Settings
    db: Database
    job: Job
    page: PageAdapter
    profile: Profile
    router: Router
    guard: SubmitGuard
    resume: Path | None
    local: LocalModel | None = None
    codex: CloudWriter | None = None
    notify: Callable[[str], Awaitable[None]] | None = None
    cover_letter: Path | None = None
    filled: list[dict[str, Any]] = field(default_factory=list)  # review payload rows
    started: float = field(default_factory=time.time)

    def log(self, kind: str, message: str, data: dict | None = None) -> None:
        self.db.log_event(self.job.id, kind, message, data)
        log.info("[job %s] %s: %s", self.job.id, kind, message)

    async def tell(self, text: str) -> None:
        if self.notify:
            try:
                await self.notify(text)
            except Exception as e:  # notifications must never break a workflow
                log.warning("notify failed: %s", e)


def display_value(v: Any, kind: FieldKind) -> str:
    if kind == FieldKind.FILE:
        return Path(str(v)).name
    if isinstance(v, bool):
        return "checked" if v else "unchecked"
    s = str(v)
    return s if len(s) <= 600 else s[:600] + "…"


class ApplicationHandler:
    name = "base"
    max_steps = 10
    url_patterns: tuple[str, ...] = ()

    @classmethod
    def matches(cls, url: str) -> bool:
        host = host_of(url)
        return any(re.search(p, host) or re.search(p, url) for p in cls.url_patterns)

    # ------------------------------------------------------------------ hooks
    async def open(self, ctx: AppContext) -> None:
        await ctx.page.goto(ctx.job.target_url)

    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        """Reach the first form step (click Apply, sign in...). Return a result to stop early."""
        if not await ctx.page.extract_fields() or not await self._has_application_fields(ctx):
            if await ctx.page.click_text(r"^\s*(apply( now| for this job| to this job)?|i'?m interested|start (your )?application)\s*$"):
                await ctx.page.settle()
        return await self.handle_login(ctx)

    async def extract(self, ctx: AppContext) -> list[FormField]:
        return [f for f in await ctx.page.extract_fields() if not self._is_noise(f)]

    async def next_page(self, ctx: AppContext) -> bool:
        btn = await ctx.page.find_next()
        if btn is None:
            return False
        await btn.click()
        await ctx.page.settle()
        return True

    async def find_submit(self, ctx: AppContext) -> Locator | None:
        return await ctx.page.find_submit()

    async def after_submit(self, ctx: AppContext) -> HandlerResult:
        for _ in range(10):
            await asyncio.sleep(1.5)
            st = await ctx.page.state()
            if st.confirmation:
                return HandlerResult(Outcome.SUBMITTED, "confirmation page detected")
            if st.mfa:
                r = await self.wait_for_human(ctx, "email/SMS verification code after submit")
                if r:
                    return r
            if st.captcha:
                r = await self.wait_for_human(ctx, "CAPTCHA after submit")
                if r:
                    return r
        st = await ctx.page.state()
        if st.errors:
            return HandlerResult(Outcome.FAILED, "submit rejected: " + "; ".join(st.errors[:3]))
        # No explicit confirmation: record as submitted but flag it for you to verify.
        return HandlerResult(Outcome.SUBMITTED, "submitted (no confirmation text found, please verify)")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_noise(f: FormField) -> bool:
        lab = f.label.lower()
        return bool(re.search(r"search|newsletter|subscribe|job alert|captcha|g-recaptcha", lab + " " + f.name.lower()))

    async def _has_application_fields(self, ctx: AppContext) -> bool:
        fields = await ctx.page.extract_fields()
        return any(f.kind == FieldKind.FILE or re.search(r"first name|email|resume", f.label, re.I) for f in fields)

    async def handle_login(self, ctx: AppContext) -> HandlerResult | None:
        st = await ctx.page.state()
        if not st.login:
            return None
        creds = get_site_credentials(host_of(ctx.page.page.url))
        if not creds:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"login required on {host_of(ctx.page.page.url)}: run "
                                 f"`uv run main.py login {ctx.page.page.url}` once, or add credentials to .env")
        user, pw = creds
        page = ctx.page.page
        # Deterministic login: credentials are typed by code only, never seen by a model.
        email = page.locator('input[type="email"]:visible, input[autocomplete="username"]:visible, input[name*="user" i]:visible, input[name*="email" i]:visible').first
        password = page.locator('input[type="password"]:visible').first
        try:
            await email.fill(user)
            await password.fill(pw)
            await password.press("Enter")
        except Exception as e:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"automatic login failed ({type(e).__name__}); please sign in manually")
        await ctx.page.settle(8000)
        st = await ctx.page.state()
        if st.mfa or st.captcha:
            return await self.wait_for_human(ctx, "MFA during login" if st.mfa else "CAPTCHA during login")
        if st.login:
            return HandlerResult(Outcome.NEEDS_HUMAN, "login did not succeed; please sign in manually")
        ctx.log("login", "signed in with stored credentials")
        return None

    async def wait_for_human(self, ctx: AppContext, reason: str) -> HandlerResult | None:
        """Give you time to complete MFA/CAPTCHA in the visible browser. None = resolved, continue."""
        ctx.log("waiting_human", reason)
        if ctx.settings.browser.headless:
            return HandlerResult(Outcome.NEEDS_HUMAN, f"{reason} (browser is headless; rerun headed)")
        await ctx.tell(f"⏸ {ctx.job.label}: {reason}. Please complete it in the browser window "
                       f"within {ctx.settings.browser.mfa_wait_seconds // 60} min.")
        deadline = time.time() + ctx.settings.browser.mfa_wait_seconds
        while time.time() < deadline:
            await asyncio.sleep(5)
            st = await ctx.page.state()
            if not (st.mfa or st.captcha):
                ctx.log("human_done", reason)
                return None
        return HandlerResult(Outcome.NEEDS_HUMAN, f"timed out waiting for: {reason}")

    async def ensure_cover_letter(self, ctx: AppContext) -> bool:
        if ctx.cover_letter or ctx.codex is None or not ctx.codex.available():
            return False
        from services.documents import write_cover_letter_pdf  # local import: optional dependency path

        text = await ctx.codex.cover_letter(ctx.router.job_context(ctx.job),
                                            ctx.profile.codex_safe_context(ctx.job.role_type or "swe"), job_id=ctx.job.id)
        if not text:
            return False
        ctx.cover_letter = await write_cover_letter_pdf(text, ctx.profile, ctx.job, ctx.settings)
        ctx.log("cover_letter", f"generated {ctx.cover_letter.name}")
        return True

    async def fill_fields(self, ctx: AppContext, fields: list[FormField], res: ResolveResult) -> list[FormField]:
        failed: list[FormField] = []
        for f in fields:
            a = res.answers.get(f.ref)
            if a is None:
                continue
            if f.kind not in (FieldKind.FILE, FieldKind.CHECKBOX) and f.current_value and str(a.value) == f.current_value:
                ok = True
            else:
                ok = await ctx.page.fill(f, a.value)
            ctx.filled.append({"label": f.label or f.name, "value": display_value(a.value, f.kind), "source": str(a.source),
                               "ok": ok})
            if not ok and f.required:
                failed.append(f)
        return failed

    def review_payload(self, ctx: AppContext) -> dict[str, Any]:
        return {
            "job": {"id": ctx.job.id, "company": ctx.job.company, "title": ctx.job.title, "url": ctx.job.target_url},
            "fields": [{"label": r["label"], "value": r["value"], "source": r["source"]} for r in ctx.filled],
        }

    def _write_log(self, ctx: AppContext, payload: dict[str, Any], outcome: str) -> Path:
        path = ctx.settings.app_logs_path / f"job_{ctx.job.id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "outcome": outcome, "handler": self.name, **payload}
        history = json.loads(path.read_text()) if path.exists() else []
        history.append(entry)
        path.write_text(json.dumps(history, indent=2, ensure_ascii=False))
        return path

    # ------------------------------------------------------------------ template method
    async def run(self, ctx: AppContext) -> HandlerResult:
        await self.open(ctx)
        st = await ctx.page.state()
        if st.closed_posting:
            return HandlerResult(Outcome.CLOSED, "posting is closed")
        if st.captcha:
            r = await self.wait_for_human(ctx, "CAPTCHA / bot check on page load")
            if r:
                return r
        r = await self.prepare(ctx)
        if r:
            return r

        submit: Locator | None = None
        for step in range(self.max_steps):
            st = await ctx.page.state()
            if st.captcha or st.mfa:
                r = await self.wait_for_human(ctx, "CAPTCHA" if st.captcha else "MFA / verification code")
                if r:
                    return r
            fields = await self.extract(ctx)
            ctx.log("step", f"step {step + 1}: {len(fields)} fields")
            res = await ctx.router.resolve(fields, ctx.job, resume=ctx.resume, cover_letter=ctx.cover_letter)
            if any(q.category == QuestionCategory.COMPLEX and q.field.kind == FieldKind.FILE for q in res.pending):
                if await self.ensure_cover_letter(ctx):
                    res = await ctx.router.resolve(fields, ctx.job, resume=ctx.resume, cover_letter=ctx.cover_letter)
            if res.pending:
                new = ctx.router.record_pending(ctx.job, res.pending)
                labels = "; ".join(q.field.label[:60] for q in res.pending[:5])
                return HandlerResult(Outcome.NEEDS_INPUT, f"{len(res.pending)} question(s) need you ({new} new): {labels}")
            failed = await self.fill_fields(ctx, fields, res)
            ctx.router.remember(ctx.job, res, fields)
            if failed:
                return HandlerResult(Outcome.RETRY, "could not fill: " + "; ".join(f.label[:50] for f in failed[:5]))
            submit = await self.find_submit(ctx)
            if submit is not None:
                break
            before = ctx.page.page.url
            if not await self.next_page(ctx):
                return HandlerResult(Outcome.FAILED, "no next or submit button found")
            errs = await ctx.page.validation_errors()
            if errs and ctx.page.page.url == before:
                return HandlerResult(Outcome.RETRY, "form errors: " + "; ".join(errs[:3]))
        else:
            return HandlerResult(Outcome.FAILED, f"form exceeded {self.max_steps} steps")

        payload = self.review_payload(ctx)
        shot = await ctx.page.screenshot(ctx.settings.screenshots_path / f"job_{ctx.job.id}_{int(time.time())}.png")
        if shot:
            payload["screenshot"] = str(shot)

        if ctx.settings.dry_run:
            self._write_log(ctx, payload, "dry_run")
            return HandlerResult(Outcome.DRY_RUN, "form completed; dry-run so not submitted", payload)

        mode = ctx.settings.approval.mode
        models_used = any(r["source"] in (str(AnswerSource.LOCAL_LLM), str(AnswerSource.CODEX)) for r in ctx.filled)
        needs_approval = mode == "manual" or (mode == "auto_simple" and models_used)
        approved = False
        if needs_approval:
            hashed = dict(payload)
            hashed.pop("screenshot", None)
            prior = ctx.db.latest_approval(ctx.job.id)
            if prior and prior["status"] == "approved" and prior["payload_hash"] == ctx.db.payload_hash(hashed):
                approved = True
            else:
                ctx.db.create_approval(ctx.job.id, hashed)
                self._write_log(ctx, payload, "awaiting_approval")
                return HandlerResult(Outcome.NEEDS_APPROVAL, "waiting for your approval", payload)
        else:
            approved = True

        try:
            await ctx.guard.submit(submit, approved=approved)
        except SubmissionRefused as e:
            return HandlerResult(Outcome.FAILED, str(e))
        result = await self.after_submit(ctx)
        self._write_log(ctx, payload, result.outcome)
        result.payload = payload
        return result
