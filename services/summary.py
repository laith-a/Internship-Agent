"""Metrics and the daily summary, computed from the SQLite database only.

* ``daily_summary(db, date=None)`` -> dict for one local calendar day (default: today)
* ``format_summary(d)``            -> plain text for Telegram and the terminal
* ``stats(db, days=7)``            -> multi-day metrics (per-day rows + totals)
* ``format_stats(s)``              -> plain text for ``stats``

Outcomes for a day come from the ``events`` table (kind ``status``, message ``"<status>[: detail]"``):
for each job the LAST status it reached that day counts, so a job that failed and then succeeded
on retry counts once, as succeeded. "Waiting" numbers are a live snapshot of the jobs table.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import date as date_cls
from datetime import datetime, timedelta
from typing import Any

from services.database import Database

LOCAL_PROVIDERS = ("mlx", "ollama")
CODEX_PROVIDERS = ("codex",)
CLAUDE_PROVIDERS = ("claude_code",)
SUCCESS_RUN_OUTCOMES = ("submitted", "dry_run", "dry_run_complete")
FAILURE_RUN_OUTCOMES = ("failed", "retry", "error", "timeout", "browser_closed", "network_down")
# Runs that never reached an application form do not count as attempts.
NOT_ATTEMPTED_OUTCOMES = ("duplicate", "skipped", "blocked", "closed", "browser_closed", "network_down")
DEFAULT_CODEX_LIMIT = 20

OUTCOME_STATUSES = ("submitted", "dry_run_complete", "failed", "skipped", "duplicate", "rejected", "blocked",
                    "waiting_input", "waiting_approval", "waiting_human")


def _day_bounds(day: str | date_cls | datetime | None) -> tuple[date_cls, float, float]:
    if day is None:
        d = datetime.now().date()
    elif isinstance(day, datetime):
        d = day.date()
    elif isinstance(day, date_cls):
        d = day
    else:
        d = datetime.strptime(str(day).strip(), "%Y-%m-%d").date()
    start = datetime(d.year, d.month, d.day).timestamp()
    end = datetime.combine(d + timedelta(days=1), datetime.min.time()).timestamp()
    return d, start, end


def _scalar(db: Database, sql: str, params: tuple = ()) -> Any:
    row = db.query_one(sql, params)
    return row[0] if row else None


def _normalize_reason(text: str) -> str:
    s = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    s = re.sub(r"https?://\S+", "<url>", s)
    s = re.sub(r"#?\d+", "N", s)
    s = re.sub(r"\s+", " ", s).strip(" .:-")
    return s[:90] or "unknown error"


def _last_status_per_job(db: Database, start: float, end: float) -> dict[int, str]:
    rows = db.query(
        "SELECT job_id, message FROM events WHERE kind='status' AND job_id IS NOT NULL AND ts>=? AND ts<? "
        "ORDER BY ts, id",
        (start, end),
    )
    last: dict[int, str] = {}
    for r in rows:
        status = (r["message"] or "").split(":", 1)[0].strip()
        if status:
            last[int(r["job_id"])] = status
    return last


def _usage(db: Database, providers: tuple[str, ...], start: float, end: float) -> dict[str, Any]:
    marks = ",".join("?" for _ in providers)
    row = db.query_one(
        f"""SELECT
              COALESCE(SUM(CASE WHEN cached=0 THEN 1 ELSE 0 END), 0) AS calls,
              COALESCE(SUM(CASE WHEN cached=1 THEN 1 ELSE 0 END), 0) AS cached,
              COALESCE(SUM(CASE WHEN cached=0 AND success=0 THEN 1 ELSE 0 END), 0) AS failures,
              COALESCE(SUM(CASE WHEN cached=0 THEN COALESCE(prompt_tokens, 0) ELSE 0 END), 0) AS prompt_tokens,
              COALESCE(SUM(CASE WHEN cached=0 THEN COALESCE(completion_tokens, 0) ELSE 0 END), 0) AS completion_tokens,
              COALESCE(SUM(CASE WHEN cached=0 THEN COALESCE(duration_ms, 0) ELSE 0 END), 0) AS duration_ms
            FROM llm_usage WHERE provider IN ({marks}) AND ts>=? AND ts<?""",
        (*providers, start, end),
    )
    d = {k: int(row[k] or 0) for k in row.keys()} if row else {}
    d["tokens"] = d.get("prompt_tokens", 0) + d.get("completion_tokens", 0)
    d["total_seconds"] = round(d.get("duration_ms", 0) / 1000, 1)
    calls = d.get("calls", 0)
    d["avg_seconds"] = round(d["total_seconds"] / calls, 1) if calls else None
    return d


def _local_usage(db: Database, start: float, end: float) -> dict[str, Any]:
    """MLX + Ollama summed, with a per-provider breakdown (only providers that were used)."""
    d = _usage(db, LOCAL_PROVIDERS, start, end)
    d["by_provider"] = {}
    for p in LOCAL_PROVIDERS:
        u = _usage(db, (p,), start, end)
        if u["calls"] or u["cached"]:
            d["by_provider"][p] = u
    return d


def _run_minutes(db: Database, start: float, end: float) -> list[float]:
    marks = ",".join("?" for _ in SUCCESS_RUN_OUTCOMES)
    rows = db.query(
        f"""SELECT started_at, ended_at FROM workflow_runs
            WHERE ended_at IS NOT NULL AND ended_at>=? AND ended_at<? AND outcome IN ({marks})""",
        (start, end, *SUCCESS_RUN_OUTCOMES),
    )
    return [max(0.0, (r["ended_at"] - r["started_at"]) / 60.0) for r in rows]


def _failure_reasons(db: Database, start: float, end: float, failed_jobs: list[int], top: int = 5) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    seen_jobs: set[int] = set()
    marks = ",".join("?" for _ in FAILURE_RUN_OUTCOMES)
    for r in db.query(
        f"""SELECT r.job_id, r.outcome, r.detail, j.last_error FROM workflow_runs r LEFT JOIN jobs j ON j.id=r.job_id
            WHERE r.ended_at IS NOT NULL AND r.ended_at>=? AND r.ended_at<? AND r.outcome IN ({marks})""",
        (start, end, *FAILURE_RUN_OUTCOMES),
    ):
        # Prefer the run's own detail; fall back to the job's last error, then the outcome label.
        reason = r["detail"] or r["last_error"] or r["outcome"].replace("_", " ")
        counter[_normalize_reason(reason)] += 1
        seen_jobs.add(int(r["job_id"]))
    # Failed jobs without a recorded run detail fall back to jobs.last_error.
    for job_id in failed_jobs:
        if job_id in seen_jobs:
            continue
        err = _scalar(db, "SELECT last_error FROM jobs WHERE id=?", (job_id,))
        counter[_normalize_reason(err or "")] += 1
    return counter.most_common(top)


def daily_summary(db: Database, date: str | date_cls | datetime | None = None, *,
                  codex_daily_limit: int = DEFAULT_CODEX_LIMIT) -> dict[str, Any]:
    """Metrics for one local calendar day. ``date`` is ``YYYY-MM-DD``, a date, or None (today)."""
    day, start, end = _day_bounds(date)

    discovered = int(_scalar(db, "SELECT COUNT(*) FROM jobs WHERE created_at>=? AND created_at<?", (start, end)) or 0)
    last = _last_status_per_job(db, start, end)
    outcome_counts = Counter(last.values())
    # submitted_at is authoritative for submissions (set by Database.set_status).
    submitted = int(_scalar(db, "SELECT COUNT(*) FROM jobs WHERE submitted_at>=? AND submitted_at<?", (start, end)) or 0)
    submitted = max(submitted, outcome_counts.get("submitted", 0))
    dry_run = outcome_counts.get("dry_run_complete", 0)
    failed_jobs = [j for j, s in last.items() if s == "failed"]
    closed = int(_scalar(db, "SELECT COUNT(*) FROM workflow_runs WHERE outcome='closed' AND ended_at>=? AND ended_at<?",
                         (start, end)) or 0)

    skip_marks = ",".join("?" for _ in NOT_ATTEMPTED_OUTCOMES)
    attempted = int(_scalar(
        db, f"""SELECT COUNT(DISTINCT job_id) FROM workflow_runs WHERE started_at>=? AND started_at<?
                AND COALESCE(outcome, '') NOT IN ({skip_marks})""", (start, end, *NOT_ATTEMPTED_OUTCOMES)) or 0)
    finished = submitted + dry_run
    attempted = max(attempted, finished + len(failed_jobs))
    completion_rate = round(finished / attempted, 3) if attempted else None

    minutes = _run_minutes(db, start, end)
    current = db.status_counts()

    codex = _usage(db, CODEX_PROVIDERS, start, end)
    codex["daily_limit"] = codex_daily_limit
    codex["remaining"] = max(0, codex_daily_limit - codex.get("calls", 0))
    claude = _usage(db, CLAUDE_PROVIDERS, start, end)

    return {
        "date": day.isoformat(),
        "discovered": discovered,
        "submitted": submitted,
        "dry_run_complete": dry_run,
        "failed": len(failed_jobs),
        "skipped": outcome_counts.get("skipped", 0),
        "duplicates": outcome_counts.get("duplicate", 0),
        "closed": closed,
        "rejected": outcome_counts.get("rejected", 0),
        "blocked": outcome_counts.get("blocked", 0),
        "attempted": attempted,
        "completion_rate": completion_rate,
        "avg_minutes": round(statistics.fmean(minutes), 1) if minutes else None,
        "median_minutes": round(statistics.median(minutes), 1) if minutes else None,
        "timed_runs": len(minutes),
        "waiting": {
            "input": int(current.get("waiting_input", 0)),
            "approval": int(current.get("waiting_approval", 0)),
            "human": int(current.get("waiting_human", 0)),
        },
        "queued": int(current.get("queued", 0)) + int(current.get("approved", 0)),
        "local_llm": _local_usage(db, start, end),
        "codex": codex,
        "claude_code": claude,
        "top_failures": _failure_reasons(db, start, end, failed_jobs),
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _mins(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f} min"


def _providers_note(loc: dict[str, Any]) -> str:
    by = loc.get("by_provider") or {}
    if not by:
        return ""
    return " (" + ", ".join(f"{p} {u['calls']}" for p, u in by.items()) + ")"


def format_summary(d: dict[str, Any]) -> str:
    """Plain text (no markdown) so it renders the same in Telegram and a terminal."""
    w, loc, cx = d["waiting"], d["local_llm"], d["codex"]
    lines = [
        f"Daily summary {d['date']}",
        "",
        f"Discovered: {d['discovered']}",
        f"Submitted: {d['submitted']}",
        f"Dry-run completed: {d['dry_run_complete']}",
        f"Failed: {d['failed']}",
        f"Skipped: {d['skipped']}  Duplicates: {d['duplicates']}  Closed: {d['closed']}",
    ]
    if d.get("rejected") or d.get("blocked"):
        lines.append(f"Rejected by you: {d.get('rejected', 0)}  Blocked (robots/access): {d.get('blocked', 0)}")
    lines += [
        f"Waiting now: input {w['input']}, approval {w['approval']}, human {w['human']}  (queued {d['queued']})",
        "",
        f"Completion rate: {_pct(d['completion_rate'])} ({d['submitted'] + d['dry_run_complete']}/{d['attempted']} attempted)",
        f"Time per application: avg {_mins(d['avg_minutes'])}, median {_mins(d['median_minutes'])}",
        "",
        f"Local model: {loc['calls']} calls, {loc['tokens']:,} tokens, {loc['total_seconds']:.1f} s total"
        + (f", {loc['failures']} failed" if loc.get("failures") else "")
        + _providers_note(loc),
        f"Codex: {cx['calls']}/{cx['daily_limit']} calls, {cx['cached']} cached hits"
        + (f", {cx['failures']} failed" if cx.get("failures") else ""),
    ]
    cc = d.get("claude_code") or {}
    if cc.get("calls") or cc.get("cached") or cc.get("failures"):
        lines.append(f"Claude Code: {cc.get('calls', 0)} calls, {cc.get('cached', 0)} cached hits"
                     + (f", {cc['failures']} failed" if cc.get("failures") else ""))
    if d["top_failures"]:
        lines += ["", "Top failure reasons:"]
        lines += [f"  {n}x {reason}" for reason, n in d["top_failures"]]
    return "\n".join(lines)


def stats(db: Database, days: int = 7, *, codex_daily_limit: int = DEFAULT_CODEX_LIMIT,
          end_date: str | date_cls | None = None) -> dict[str, Any]:
    """Metrics for the last ``days`` local days (ending today or ``end_date``), oldest first."""
    days = max(1, int(days))
    last_day, _, _ = _day_bounds(end_date)
    per_day = [daily_summary(db, last_day - timedelta(days=i), codex_daily_limit=codex_daily_limit)
               for i in range(days - 1, -1, -1)]
    first_day = last_day - timedelta(days=days - 1)
    _, start, _ = _day_bounds(first_day)
    _, _, end = _day_bounds(last_day)

    keys = ("discovered", "submitted", "dry_run_complete", "failed", "skipped", "duplicates", "closed",
            "rejected", "blocked", "attempted")
    totals: dict[str, Any] = {k: sum(d[k] for d in per_day) for k in keys}
    finished = totals["submitted"] + totals["dry_run_complete"]
    totals["completion_rate"] = round(finished / totals["attempted"], 3) if totals["attempted"] else None
    minutes = _run_minutes(db, start, end)
    totals["avg_minutes"] = round(statistics.fmean(minutes), 1) if minutes else None
    totals["median_minutes"] = round(statistics.median(minutes), 1) if minutes else None
    totals["local_llm"] = _local_usage(db, start, end)
    totals["codex"] = _usage(db, CODEX_PROVIDERS, start, end)
    totals["claude_code"] = _usage(db, CLAUDE_PROVIDERS, start, end)
    reasons: Counter[str] = Counter()
    for d in per_day:
        for reason, n in d["top_failures"]:
            reasons[reason] += n
    totals["top_failures"] = reasons.most_common(5)

    by_ats = {r["ats"] or "unknown": int(r["n"]) for r in db.query(
        """SELECT ats, COUNT(*) n FROM jobs WHERE status IN ('submitted','dry_run_complete')
           AND updated_at>=? AND updated_at<? GROUP BY ats ORDER BY n DESC""", (start, end))}
    by_source = {r["source"]: int(r["n"]) for r in db.query(
        "SELECT source, COUNT(*) n FROM jobs WHERE created_at>=? AND created_at<? GROUP BY source ORDER BY n DESC",
        (start, end))}

    return {
        "start": first_day.isoformat(),
        "end": last_day.isoformat(),
        "days": days,
        "per_day": per_day,
        "totals": totals,
        "completed_by_ats": by_ats,
        "discovered_by_source": by_source,
        "current_status": db.status_counts(),
    }


def format_stats(s: dict[str, Any]) -> str:
    t = s["totals"]
    lines = [
        f"Stats {s['start']} .. {s['end']} ({s['days']} days)",
        "",
        "date        found  sub  dry  fail  skip",
    ]
    for d in s["per_day"]:
        lines.append(f"{d['date']}  {d['discovered']:>5}  {d['submitted']:>3}  {d['dry_run_complete']:>3}  "
                     f"{d['failed']:>4}  {d['skipped']:>4}")
    lines += [
        "",
        f"Totals: discovered {t['discovered']}, submitted {t['submitted']}, dry-run {t['dry_run_complete']}, "
        f"failed {t['failed']}, skipped {t['skipped']}, duplicates {t['duplicates']}",
        f"Completion rate: {_pct(t['completion_rate'])}; time per application avg {_mins(t['avg_minutes'])}, "
        f"median {_mins(t['median_minutes'])}",
        f"Local model: {t['local_llm']['calls']} calls, {t['local_llm']['tokens']:,} tokens, "
        f"{t['local_llm']['total_seconds']:.1f} s{_providers_note(t['local_llm'])}",
        f"Codex: {t['codex']['calls']} calls, {t['codex']['cached']} cached hits",
        f"Claude Code: {t['claude_code']['calls']} calls, {t['claude_code']['cached']} cached hits",
    ]
    if s["completed_by_ats"]:
        lines.append("Completed by ATS: " + ", ".join(f"{k} {v}" for k, v in s["completed_by_ats"].items()))
    if s["discovered_by_source"]:
        lines.append("Discovered by source: " + ", ".join(f"{k} {v}" for k, v in s["discovered_by_source"].items()))
    if t["top_failures"]:
        lines += ["", "Top failure reasons:"] + [f"  {n}x {r}" for r, n in t["top_failures"]]
    return "\n".join(lines)
