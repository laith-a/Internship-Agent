"""Main application loop.

* One browser workflow at a time (settings.browser.max_concurrent_workflows, default 1).
* Jobs waiting on you (questions, approvals, MFA) are parked; the loop keeps processing others.
* Crash safety: in_progress jobs are recovered on start; browser closures and network outages
  requeue the job without burning an attempt; a lock file prevents two daemons.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import time
import traceback
from contextlib import suppress
from datetime import datetime
from typing import Any

from agents.browser import BrowserClosedError, BrowserManager, NetworkDownError, PageAdapter, SubmitGuard
from agents.router import Router
from ats.base import AppContext, HandlerResult, Outcome
from ats.registry import handler_for
from core.config import Settings
from core.interfaces import CloudWriter, LocalModel, Notifier
from core.models import JobStatus
from core.profile import Profile
from core.roles import classify_role
from core.urls import canonicalize, dedupe_key, detect_ats, external_id
from services.access import RateLimiter, RobotsPolicy
from services.answer_bank import AnswerBank
from services.database import Database, Job, backoff_time, next_midnight, now

log = logging.getLogger(__name__)

WORKFLOW_TIMEOUT_S = 20 * 60


class AlreadyRunning(RuntimeError):
    pass


class InstanceLock:
    def __init__(self, path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            os.close(self.fd)
            raise AlreadyRunning("another agent instance is already running") from e
        os.ftruncate(self.fd, 0)
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)


def requeue_if_answered(db: Database, job_id: int) -> bool:
    """When the last pending question of a waiting job is answered, put it back in the queue."""
    job = db.get_job(job_id)
    if job and job.status == JobStatus.WAITING_INPUT and not db.pending_questions(job_id):
        db.set_status(job_id, JobStatus.QUEUED, "answers received", next_attempt_at=0)
        return True
    return False


class Orchestrator:
    def __init__(self, settings: Settings, db: Database, profile: Profile, *, local: LocalModel | None = None,
                 codex: CloudWriter | None = None, notifier: Notifier | None = None,
                 browser: BrowserManager | None = None, sources: list[Any] | None = None):
        self.settings = settings
        self.db = db
        self.profile = profile
        self.bank = AnswerBank(settings.answer_bank_path)
        self.local = local
        self.codex = codex
        self.notifier = notifier
        ga = settings.generic_agent
        port = 9333 if (ga.backend == "browser_use" and ga.allow_browser_use_python) else None
        self.browser = browser or BrowserManager(settings, remote_debugging_port=port)
        self.router = Router(settings, db, profile, self.bank, local=local, codex=codex)
        self.rate = RateLimiter(settings.rate_limits)
        self.robots = RobotsPolicy(settings.rate_limits)
        self.sources = sources or []
        self.guard = SubmitGuard(settings)
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._network_down_until = 0.0

    # ------------------------------------------------------------------ lifecycle
    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def wake(self) -> None:
        self._wake.set()

    async def notify(self, text: str) -> None:
        if self.notifier is None:
            log.info("notify: %s", text)
            return
        try:
            await self.notifier.notify(text)
        except Exception as e:
            log.warning("notification failed: %s", e)

    async def run(self, *, once: bool = False) -> None:
        """once=True: drain the runnable queue and return (used by `start --once` and tests)."""
        recovered = self.db.recover_interrupted()
        if recovered:
            log.info("recovered %d interrupted job(s)", recovered)
        self.db.log_event(None, "agent", f"started (dry_run={self.settings.dry_run}, approval={self.settings.approval.mode})")
        background: list[asyncio.Task] = []
        if not once:
            background.append(asyncio.create_task(self._sources_loop(), name="sources"))
            background.append(asyncio.create_task(self._housekeeping_loop(), name="housekeeping"))
        try:
            await self._worker_loop(once=once)
        finally:
            for t in background:
                t.cancel()
            for t in background:
                with suppress(asyncio.CancelledError, Exception):
                    await t
            await self.browser.close()
            self.db.log_event(None, "agent", "stopped")

    async def _sleep(self, seconds: float) -> None:
        self._wake.clear()
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._wake.wait(), timeout=seconds)

    # ------------------------------------------------------------------ worker
    async def _worker_loop(self, *, once: bool) -> None:
        while not self._stop.is_set():
            if self.db.is_paused():
                if once:
                    return
                await self._sleep(self.settings.poll_interval_s)
                continue
            if now() < self._network_down_until:
                await self._sleep(min(30, self._network_down_until - now()))
                continue
            if self._daily_cap_reached():
                if once:
                    return
                await self._sleep(min(600, next_midnight() - now()))
                continue
            job = self.db.claim_next_job()
            if job is None:
                if once:
                    return
                await self._sleep(self.settings.poll_interval_s)
                continue
            await self.process(job)

    def _daily_cap_reached(self) -> bool:
        return self.db.submitted_today() >= self.settings.targeting.max_applications_per_day

    # ------------------------------------------------------------------ one job
    async def process(self, job: Job) -> HandlerResult | None:
        run_id = self.db.start_run(job.id, "pending")
        outcome_label = "error"
        detail = ""
        page = None
        try:
            # 1. duplicates
            dup = self.db.has_submitted_duplicate(job)
            if dup:
                self.db.set_status(job.id, JobStatus.DUPLICATE, f"same role as job #{dup.id}")
                outcome_label = "duplicate"
                return None
            # 2. role targeting
            if not job.role_type:
                decision = classify_role(job.title, job.description, wanted=list(self.settings.targeting.role_types),
                                         exclude_keywords=self.settings.targeting.exclude_title_keywords)
                if not decision.relevant and decision.confident:
                    self.db.set_status(job.id, JobStatus.SKIPPED, decision.reason)
                    outcome_label = "skipped"
                    return None
                self.db.update_job(job.id, role_type=decision.role_type or self.profile.resumes.default)
                job = self.db.get_job(job.id)  # type: ignore[assignment]

            page = await self.browser.new_page()
            adapter = PageAdapter(page, self.settings)

            # 3. Jobright listing -> employer apply URL
            if (job.ats == "jobright" or detect_ats(job.target_url) == "jobright") and not job.apply_url:
                resolved = await self._resolve_jobright(job, adapter)
                if resolved is None:
                    return None
                job = resolved

            # 4. access policy
            if self.settings.rate_limits.respect_robots_for_applications and not await self.robots.allowed(job.target_url):
                self.db.set_status(job.id, JobStatus.BLOCKED, "disallowed by robots.txt")
                outcome_label = "blocked"
                return None
            await self.rate.wait(job.target_url)

            # 5. run the handler
            handler = handler_for(job.target_url, job.ats if job.ats != "jobright" else None, cdp_url=self.browser.cdp_url)
            self.db.execute("UPDATE workflow_runs SET handler=? WHERE id=?", (handler.name, run_id))
            ctx = AppContext(settings=self.settings, db=self.db, job=job, page=adapter, profile=self.profile,
                             router=self.router, guard=self.guard,
                             resume=self.profile.resume_path(job.role_type or self.profile.resumes.default, self.settings),
                             local=self.local, codex=self.codex, notify=self.notify)
            if ctx.resume is None:
                self.db.log_event(job.id, "warning", "no resume file found for role type " + str(job.role_type))
            result = await asyncio.wait_for(handler.run(ctx), timeout=WORKFLOW_TIMEOUT_S)
            outcome_label = str(result.outcome)
            detail = result.message
            await self._apply_result(job, result)
            return result
        except BrowserClosedError as e:
            outcome_label = "browser_closed"
            detail = str(e)[:300]
            log.warning("browser closed during job %s: %s", job.id, e)
            await self.browser.restart()
            self._requeue_without_penalty(job, "browser was closed; will retry")
        except NetworkDownError as e:
            outcome_label = "network_down"
            detail = str(e)[:300]
            self._network_down_until = now() + 120
            self._requeue_without_penalty(job, f"network unavailable: {str(e).splitlines()[0][:120]}")
        except asyncio.TimeoutError:
            outcome_label = "timeout"
            self._retry_or_fail(job, f"workflow exceeded {WORKFLOW_TIMEOUT_S // 60} min")
        except Exception as e:  # never let one job kill the loop
            outcome_label = "error"
            detail = f"{type(e).__name__}: {e}"[:300]
            log.error("job %s crashed: %s", job.id, traceback.format_exc())
            self._retry_or_fail(job, f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        finally:
            if page is not None:
                with suppress(Exception):
                    await page.close()
            self.db.end_run(run_id, outcome_label, detail)
        return None

    async def _resolve_jobright(self, job: Job, adapter: PageAdapter) -> Job | None:
        from services.jobright import resolve_apply_url

        await self.rate.wait(job.url)
        await adapter.goto(job.url)
        apply_url = await resolve_apply_url(adapter, job)
        if not apply_url:
            self.db.set_status(job.id, JobStatus.WAITING_HUMAN,
                               "could not find the employer apply link on Jobright (login wall?). "
                               f"Run `uv run main.py login https://jobright.ai` or add the URL with `add`.")
            await self.notify(f"⏸ {job.label}: Jobright apply link not found; sign in to Jobright once with `login`.")
            return None
        canon = canonicalize(apply_url)
        ext = external_id(apply_url)
        twin = self.db.find_job_by_canonical(canon)
        if twin is None and ext:
            row = self.db.query_one("SELECT id FROM jobs WHERE external_id=? AND id != ?", (ext, job.id))
            twin = self.db.get_job(row["id"]) if row else None
        if twin is not None and twin.id != job.id:
            self.db.set_status(job.id, JobStatus.DUPLICATE, f"same posting as job #{twin.id}", apply_url=apply_url)
            return None
        self.db.update_job(job.id, apply_url=apply_url, ats=detect_ats(apply_url), external_id=ext,
                           dedupe_key=job.dedupe_key or dedupe_key(job.company, job.title))
        self.db.log_event(job.id, "resolved", f"apply URL: {apply_url}")
        return self.db.get_job(job.id)

    async def _apply_result(self, job: Job, r: HandlerResult) -> None:
        o = r.outcome
        if o == Outcome.SUBMITTED:
            self.db.set_status(job.id, JobStatus.SUBMITTED, r.message, last_error=None)
            await self.notify(f"✅ Submitted {job.label}" + (f" ({r.message})" if "verify" in r.message else ""))
        elif o == Outcome.DRY_RUN:
            self.db.set_status(job.id, JobStatus.DRY_RUN_COMPLETE, r.message, last_error=None)
        elif o == Outcome.NEEDS_INPUT:
            self.db.set_status(job.id, JobStatus.WAITING_INPUT, r.message)
            await self._flush()
        elif o == Outcome.NEEDS_APPROVAL:
            self.db.set_status(job.id, JobStatus.WAITING_APPROVAL, r.message)
            await self._flush()
        elif o == Outcome.NEEDS_HUMAN:
            self.db.set_status(job.id, JobStatus.WAITING_HUMAN, r.message, last_error=r.message)
            await self.notify(f"⏸ {job.label}: {r.message}\nWhen done: /retry {job.id} or `uv run main.py retry {job.id}`")
        elif o == Outcome.RETRY:
            self._retry_or_fail(job, r.message)
        elif o == Outcome.CLOSED:
            self.db.set_status(job.id, JobStatus.SKIPPED, "posting closed")
        elif o == Outcome.SKIPPED:
            self.db.set_status(job.id, JobStatus.SKIPPED, r.message)
        else:
            self.db.set_status(job.id, JobStatus.FAILED, r.message, last_error=r.message)
            await self.notify(f"❌ {job.label}: {r.message}")

    def _retry_or_fail(self, job: Job, message: str) -> None:
        fresh = self.db.get_job(job.id)
        attempts = fresh.attempts if fresh else job.attempts
        prev = self.db.kv_get(f"job:{job.id}:claimed_from", "queued")
        if attempts < self.settings.max_attempts_per_job:
            status = JobStatus.APPROVED if prev == "approved" else JobStatus.QUEUED
            self.db.set_status(job.id, status, f"retry later: {message}", last_error=message,
                               next_attempt_at=backoff_time(attempts))
        else:
            self.db.set_status(job.id, JobStatus.FAILED, message, last_error=message)

    def _requeue_without_penalty(self, job: Job, message: str) -> None:
        prev = self.db.kv_get(f"job:{job.id}:claimed_from", "queued")
        self.db.execute("UPDATE jobs SET attempts=MAX(attempts-1, 0) WHERE id=?", (job.id,))
        status = JobStatus.APPROVED if prev == "approved" else JobStatus.QUEUED
        self.db.set_status(job.id, status, message, next_attempt_at=now() + 60)

    async def _flush(self) -> None:
        if self.notifier is not None:
            try:
                await self.notifier.flush_pending()
            except Exception as e:
                log.warning("notifier flush failed: %s", e)

    # ------------------------------------------------------------------ background loops
    async def poll_sources_once(self) -> int:
        """Run every configured source once. Returns the number of new jobs."""
        total = 0
        for src in self.sources:
            try:
                new = await src.poll()
            except Exception as e:
                log.warning("source %s failed: %s", type(src).__name__, e)
                self.db.log_event(None, "source_error", f"{type(src).__name__}: {e}")
                continue
            n = len(new) if isinstance(new, list) else int(new or 0)
            total += n
            if isinstance(new, list):
                from services.watcher import announce

                for j in new[:5]:
                    if str(getattr(j, "source", "")).startswith("watcher"):
                        await self.notify(announce(j))
        if total:
            self.wake()
        return total

    async def _sources_loop(self) -> None:
        intervals = [s.poll_interval_minutes for s in (self.settings.sources.jobright_github, self.settings.sources.watcher) if s.enabled]
        interval = 60 * (min(intervals) if intervals else 120)
        while not self._stop.is_set():
            await self.poll_sources_once()
            await self._sleep(interval)

    async def _housekeeping_loop(self) -> None:
        from services.summary import daily_summary, format_summary

        while not self._stop.is_set():
            await self._flush()
            today = datetime.now().strftime("%Y-%m-%d")
            if datetime.now().hour >= 21 and self.db.kv_get("summary:last_date") != today:
                try:
                    await self.notify(format_summary(daily_summary(self.db)))
                except Exception as e:
                    log.warning("daily summary failed: %s", e)
                self.db.kv_set("summary:last_date", today)
            await self._remind_pending()
            await self._sleep(60)

    async def _remind_pending(self) -> None:
        """Nudge you about unanswered questions/approvals every telegram.question_reminder_hours."""
        hours = self.settings.telegram.question_reminder_hours
        if hours <= 0:
            return
        last = float(self.db.kv_get("reminder:last", "0") or 0)
        if now() - last < hours * 3600:
            return
        cutoff = now() - hours * 3600
        q = self.db.query_one("SELECT COUNT(*) n FROM questions WHERE status='pending' AND created_at < ?", (cutoff,))
        a = self.db.query_one("SELECT COUNT(*) n FROM approvals WHERE status='pending' AND created_at < ?", (cutoff,))
        nq, na = int(q["n"]), int(a["n"])
        if nq or na:
            await self.notify(f"⏰ Waiting on you: {nq} question(s), {na} approval(s). /status for details.")
        self.db.kv_set("reminder:last", str(now()))


def started_at() -> float:
    return time.time()
