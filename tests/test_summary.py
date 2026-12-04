from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from core.models import JobStatus
from services.database import Database
from services.summary import daily_summary, format_stats, format_summary, stats

DAY = datetime(2026, 11, 20)
T0 = datetime(2026, 11, 20, 10, 0).timestamp()


def _job(db: Database, n: int, *, created: float, source: str = "jobright_github", ats: str = "greenhouse") -> int:
    job, _ = db.add_job(canonical_url=f"https://example.com/jobs/{n}", url=f"https://example.com/jobs/{n}",
                        source=source, company=f"Co{n}", title="SWE Intern", ats=ats)
    db.execute("UPDATE jobs SET created_at=?, updated_at=? WHERE id=?", (created, created, job.id))
    db.execute("UPDATE events SET ts=? WHERE job_id=?", (created, job.id))
    return job.id


def _status(db: Database, job_id: int, status: JobStatus, ts: float, msg: str = "", **extra) -> None:
    db.set_status(job_id, status, msg, **extra)
    db.execute("UPDATE events SET ts=? WHERE id=(SELECT MAX(id) FROM events)", (ts,))
    db.execute("UPDATE jobs SET updated_at=? WHERE id=?", (ts, job_id))
    if status == JobStatus.SUBMITTED:
        db.execute("UPDATE jobs SET submitted_at=? WHERE id=?", (ts, job_id))


def _run(db: Database, job_id: int, start: float, minutes: float, outcome: str, detail: str = "") -> None:
    rid = db.start_run(job_id, "greenhouse")
    db.execute("UPDATE workflow_runs SET started_at=?, ended_at=?, outcome=?, detail=? WHERE id=?",
               (start, start + minutes * 60, outcome, detail, rid))


def _usage(db: Database, provider: str, ts: float, *, cached: bool = False, success: bool = True,
           pt: int | None = 100, ct: int | None = 50, ms: int = 2000) -> None:
    db.record_usage(provider=provider, model="m", purpose="classify", job_id=None, prompt_chars=10, output_chars=5,
                    duration_ms=ms, success=success, prompt_tokens=pt, completion_tokens=ct, cached=cached)
    db.execute("UPDATE llm_usage SET ts=? WHERE id=(SELECT MAX(id) FROM llm_usage)", (ts,))


@pytest.fixture
def seeded(db: Database) -> Database:
    h = 3600
    # 6 jobs discovered on DAY, 1 the day before
    ids = [_job(db, i, created=T0 + i * 60) for i in range(6)]
    old = _job(db, 99, created=T0 - 86400, source="watcher", ats="lever")

    _status(db, ids[0], JobStatus.SUBMITTED, T0 + 1 * h)
    _run(db, ids[0], T0 + 0.5 * h, 4, "submitted")
    _status(db, ids[1], JobStatus.DRY_RUN_COMPLETE, T0 + 2 * h)
    _run(db, ids[1], T0 + 1.5 * h, 6, "dry_run")
    _status(db, ids[2], JobStatus.DRY_RUN_COMPLETE, T0 + 2.5 * h)
    _run(db, ids[2], T0 + 2.2 * h, 11, "dry_run")
    # failed then retried and failed again -> one failure with run detail
    _run(db, ids[3], T0 + 3 * h, 2, "retry", "Timeout 30000ms exceeded waiting for #submit")
    _status(db, ids[3], JobStatus.FAILED, T0 + 3.5 * h, last_error="Timeout 30000ms exceeded")
    _run(db, ids[3], T0 + 3.4 * h, 2, "failed", "Timeout 45000ms exceeded waiting for #submit")
    # failure without a run row -> falls back to last_error
    _status(db, ids[4], JobStatus.FAILED, T0 + 4 * h, last_error="resume upload rejected")
    _status(db, ids[5], JobStatus.DUPLICATE, T0 + 4 * h)
    _run(db, ids[5], T0 + 4 * h, 0.1, "duplicate")  # not an attempt
    # crashed run without detail (as the orchestrator records it): reason comes from jobs.last_error
    crashed = _job(db, 60, created=T0 - 2 * 86400)
    _run(db, crashed, T0 + 4.5 * h, 1, "error")
    _status(db, crashed, JobStatus.QUEUED, T0 + 4.6 * h, "retry later", last_error="ValueError: boom 12")
    _status(db, old, JobStatus.SKIPPED, T0 + 5 * h)
    _run(db, old, T0 + 5 * h, 1, "closed", "posting closed")
    # live snapshot of waiting jobs
    w = _job(db, 50, created=T0 + 6 * h)
    _status(db, w, JobStatus.WAITING_INPUT, T0 + 6 * h)
    w2 = _job(db, 51, created=T0 + 6 * h)
    _status(db, w2, JobStatus.WAITING_APPROVAL, T0 + 6 * h)

    for _ in range(3):
        _usage(db, "mlx", T0 + h)
    _usage(db, "ollama", T0 + h, pt=None, ct=None, ms=1000)
    _usage(db, "mlx", T0 + h, success=False, pt=None, ct=None, ms=500)
    _usage(db, "codex", T0 + 2 * h, ms=30000)
    _usage(db, "codex", T0 + 2 * h, cached=True)
    _usage(db, "codex", T0 + 2 * h, cached=True)
    _usage(db, "codex", T0 - 86400)  # previous day: excluded
    return db


def test_daily_summary_numbers(seeded: Database) -> None:
    d = daily_summary(seeded, "2026-11-20", codex_daily_limit=20)
    assert d["date"] == "2026-11-20"
    assert d["discovered"] == 8
    assert d["submitted"] == 1
    assert d["dry_run_complete"] == 2
    assert d["failed"] == 2
    assert d["skipped"] == 1 and d["duplicates"] == 1 and d["closed"] == 1
    assert d["waiting"] == {"input": 1, "approval": 1, "human": 0}
    # attempted: distinct jobs with runs (ids 0-3 + old) = 5, but at least finished + failed (3 + 2)
    assert d["attempted"] == 5
    assert d["completion_rate"] == pytest.approx(0.6)
    assert d["avg_minutes"] == pytest.approx(7.0)
    assert d["median_minutes"] == pytest.approx(6.0)

    loc = d["local_llm"]
    assert loc["calls"] == 5
    assert loc["failures"] == 1
    assert loc["tokens"] == 3 * 150
    assert loc["total_seconds"] == pytest.approx(7.5)
    assert set(loc["by_provider"]) == {"mlx", "ollama"}
    assert loc["by_provider"]["mlx"]["calls"] == 4
    assert loc["by_provider"]["ollama"]["calls"] == 1

    cx = d["codex"]
    assert cx["calls"] == 1 and cx["cached"] == 2
    assert cx["daily_limit"] == 20 and cx["remaining"] == 19

    reasons = dict(d["top_failures"])
    assert reasons["Timeout Nms exceeded waiting for #submit"] == 2
    assert reasons["resume upload rejected"] == 1
    assert reasons["ValueError: boom N"] == 1


def test_format_summary(seeded: Database) -> None:
    text = format_summary(daily_summary(seeded, "2026-11-20"))
    assert text.startswith("Daily summary 2026-11-20")
    for snippet in ("Discovered: 8", "Submitted: 1", "Dry-run completed: 2", "Failed: 2",
                    "Duplicates: 1", "Closed: 1", "Waiting now: input 1, approval 1, human 0",
                    "Completion rate: 60% (3/5 attempted)", "avg 7.0 min, median 6.0 min",
                    "Local model: 5 calls, 450 tokens", "mlx 4, ollama 1",
                    "Codex: 1/20 calls, 2 cached hits", "Top failure reasons:", "2x Timeout"):
        assert snippet in text, snippet
    assert "*" not in text and "<b>" not in text  # plain text for Telegram


def test_empty_day(db: Database) -> None:
    d = daily_summary(db, "2020-01-01")
    assert d["discovered"] == 0 and d["attempted"] == 0
    assert d["completion_rate"] is None and d["avg_minutes"] is None
    text = format_summary(d)
    assert "Completion rate: n/a" in text and "Top failure" not in text


def test_default_date_is_today(db: Database) -> None:
    assert daily_summary(db)["date"] == datetime.now().date().isoformat()
    assert daily_summary(db, DAY.date())["date"] == "2026-11-20"


def test_stats_multi_day(seeded: Database) -> None:
    s = stats(seeded, days=3, end_date="2026-11-21")
    assert s["start"] == "2026-11-19" and s["end"] == "2026-11-21"
    assert [d["date"] for d in s["per_day"]] == ["2026-11-19", "2026-11-20", "2026-11-21"]
    t = s["totals"]
    assert t["discovered"] == 9  # old job created 2026-11-19 is inside the window
    assert t["submitted"] == 1 and t["dry_run_complete"] == 2 and t["failed"] == 2
    assert t["codex"]["calls"] == 2  # includes the previous-day call
    assert s["discovered_by_source"] == {"jobright_github": 8, "watcher": 1}
    assert s["completed_by_ats"] == {"greenhouse": 3}
    out = format_stats(s)
    assert "Stats 2026-11-19 .. 2026-11-21 (3 days)" in out
    assert "Completed by ATS: greenhouse 3" in out
    one = stats(seeded, days=1, end_date=DAY.date() + timedelta(days=0))
    assert len(one["per_day"]) == 1
