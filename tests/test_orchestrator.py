from __future__ import annotations

import pytest

import services.orchestrator as orch_mod
from agents.browser import BrowserClosedError, NetworkDownError
from ats.base import ApplicationHandler, HandlerResult, Outcome
from core.models import JobStatus
from core.urls import dedupe_key
from services.orchestrator import AlreadyRunning, InstanceLock, Orchestrator, requeue_if_answered
from tests.helpers import add_job


class RecordingNotifier:
    def __init__(self):
        self.messages: list[str] = []
        self.flushes = 0

    async def notify(self, text):
        self.messages.append(text)

    async def flush_pending(self):
        self.flushes += 1


class ScriptedHandler(ApplicationHandler):
    """Returns queued outcomes / raises queued exceptions instead of touching the page."""

    script: list = []
    name = "scripted"

    async def run(self, ctx):
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def scripted(monkeypatch):
    ScriptedHandler.script = []
    monkeypatch.setattr(orch_mod, "handler_for", lambda url, ats=None, **kw: ScriptedHandler())
    return ScriptedHandler.script


def make_orch(settings, db, profile, notifier=None):
    return Orchestrator(settings, db, profile, notifier=notifier)


async def test_end_to_end_dry_run_with_real_handler(settings, db, profile, mock_server, monkeypatch):
    monkeypatch.setattr(orch_mod, "handler_for", lambda url, ats=None, **kw: ApplicationHandler())
    from services.answer_bank import AnswerBank

    AnswerBank(settings.answer_bank_path).save("What is your favorite color?", "Blue")
    job = add_job(db, mock_server.base + "/basic/apply.html")
    notifier = RecordingNotifier()
    await make_orch(settings, db, profile, notifier).run(once=True)
    assert db.get_job(job.id).status == JobStatus.DRY_RUN_COMPLETE
    assert mock_server.posts == []
    run = db.runs_since(0)[0]
    assert run["outcome"] == "dry_run" and run["handler"] == "base"
    assert (settings.app_logs_path / f"job_{job.id}.json").exists()


async def test_waiting_jobs_do_not_block_queue(settings, db, profile, scripted):
    j1 = add_job(db, "https://a.example/1", title="SWE Intern A")
    j2 = add_job(db, "https://b.example/2", title="SWE Intern B")
    scripted += [HandlerResult(Outcome.NEEDS_INPUT, "1 question"), HandlerResult(Outcome.DRY_RUN, "ok")]
    notifier = RecordingNotifier()
    await make_orch(settings, db, profile, notifier).run(once=True)
    assert db.get_job(j1.id).status == JobStatus.WAITING_INPUT
    assert db.get_job(j2.id).status == JobStatus.DRY_RUN_COMPLETE
    assert notifier.flushes >= 1


async def test_duplicate_detection(settings, db, profile, scripted):
    first, _ = db.add_job(canonical_url="https://x.example/1", url="https://x.example/1", source="t", company="Acme",
                          title="Software Engineer Intern", dedupe_key=dedupe_key("Acme", "Software Engineer Intern"))
    db.set_status(first.id, JobStatus.SUBMITTED)
    dup, _ = db.add_job(canonical_url="https://y.example/2", url="https://y.example/2", source="t", company="ACME Inc.",
                        title="Software Engineer Internship - Summer 2027",
                        dedupe_key=dedupe_key("ACME Inc.", "Software Engineer Internship - Summer 2027"))
    await make_orch(settings, db, profile).run(once=True)
    assert db.get_job(dup.id).status == JobStatus.DUPLICATE
    assert scripted == []  # handler never called


async def test_browser_closed_requeues_without_penalty(settings, db, profile, scripted):
    job = add_job(db, "https://a.example/1")
    scripted += [BrowserClosedError("Target page, context or browser has been closed")]
    o = make_orch(settings, db, profile)
    claimed = db.claim_next_job()
    await o.process(claimed)
    j = db.get_job(job.id)
    assert j.status == JobStatus.QUEUED and j.attempts == 0 and j.next_attempt_at > 0
    await o.browser.close()


async def test_network_down_backs_off(settings, db, profile, scripted):
    job = add_job(db, "https://a.example/1")
    scripted += [NetworkDownError("net::ERR_INTERNET_DISCONNECTED")]
    o = make_orch(settings, db, profile)
    await o.process(db.claim_next_job())
    assert db.get_job(job.id).status == JobStatus.QUEUED
    assert o._network_down_until > 0
    await o.browser.close()


async def test_retry_then_fail_after_max_attempts(settings, db, profile, scripted):
    settings.max_attempts_per_job = 2
    job = add_job(db, "https://a.example/1")
    o = make_orch(settings, db, profile)
    scripted += [HandlerResult(Outcome.RETRY, "form errors"), RuntimeError("boom")]
    await o.process(db.claim_next_job())
    assert db.get_job(job.id).status == JobStatus.QUEUED
    db.update_job(job.id, next_attempt_at=0)
    await o.process(db.claim_next_job())
    j = db.get_job(job.id)
    assert j.status == JobStatus.FAILED and "boom" in j.last_error
    await o.browser.close()


async def test_pause_and_daily_cap(settings, db, profile, scripted):
    add_job(db, "https://a.example/1")
    db.set_paused(True)
    await make_orch(settings, db, profile).run(once=True)
    assert db.list_jobs("queued")
    db.set_paused(False)
    settings.targeting.max_applications_per_day = 0
    await make_orch(settings, db, profile).run(once=True)
    assert db.list_jobs("queued")  # cap reached: nothing processed


async def test_irrelevant_role_skipped(settings, db, profile, scripted):
    job, _ = db.add_job(canonical_url="https://m.example/1", url="https://m.example/1", source="t",
                        company="Acme", title="Mechanical Engineering Intern")
    await make_orch(settings, db, profile).run(once=True)
    assert db.get_job(job.id).status == JobStatus.SKIPPED


async def test_needs_human_notifies(settings, db, profile, scripted):
    job = add_job(db, "https://a.example/1")
    scripted += [HandlerResult(Outcome.NEEDS_HUMAN, "login required")]
    n = RecordingNotifier()
    await make_orch(settings, db, profile, n).run(once=True)
    assert db.get_job(job.id).status == JobStatus.WAITING_HUMAN
    assert any("login required" in m for m in n.messages)


def test_requeue_if_answered(db):
    job = add_job(db, "https://a.example/1")
    db.set_status(job.id, JobStatus.WAITING_INPUT)
    qid = db.add_question(job.id, "favorite color", "Favorite color?", "text", [], "personal")
    assert not requeue_if_answered(db, job.id)
    db.answer_question(qid, "Blue", "job")
    assert requeue_if_answered(db, job.id)
    assert db.get_job(job.id).status == JobStatus.QUEUED


def test_instance_lock(tmp_path):
    with InstanceLock(tmp_path / "agent.lock"):
        with pytest.raises(AlreadyRunning):
            with InstanceLock(tmp_path / "agent.lock"):
                pass
