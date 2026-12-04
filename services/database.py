"""SQLite persistence: jobs, history, questions, answers, approvals, usage metrics.

WAL mode lets the CLI inspect/modify state while the daemon runs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from core.models import JobStatus

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    canonical_url TEXT NOT NULL UNIQUE,
    url TEXT NOT NULL,
    apply_url TEXT,
    source TEXT NOT NULL,
    company TEXT,
    title TEXT,
    location TEXT,
    role_type TEXT,
    ats TEXT,
    external_id TEXT,
    dedupe_key TEXT,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    description TEXT,
    posted_at TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    submitted_at REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_jobs_dedupe ON jobs(dedupe_key);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    job_id INTEGER,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    message TEXT,
    data TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    question_norm TEXT NOT NULL,
    label TEXT NOT NULL,
    kind TEXT NOT NULL,
    options TEXT,
    category TEXT,
    reason TEXT,
    suggestion TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    answer TEXT,
    scope TEXT,
    telegram_message_id INTEGER,
    created_at REAL NOT NULL,
    answered_at REAL,
    UNIQUE(job_id, question_norm)
);
CREATE INDEX IF NOT EXISTS idx_questions_status ON questions(status);


CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    payload TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    telegram_message_id INTEGER,
    created_at REAL NOT NULL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_approvals_job ON approvals(job_id, status);

CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    provider TEXT NOT NULL,
    model TEXT,
    purpose TEXT,
    job_id INTEGER,
    prompt_chars INTEGER,
    output_chars INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    duration_ms INTEGER,
    success INTEGER NOT NULL,
    cached INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_usage_ts ON llm_usage(provider, ts);

CREATE TABLE IF NOT EXISTS gen_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_runs (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL,
    handler TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    outcome TEXT,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_started ON workflow_runs(started_at);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def now() -> float:
    return time.time()


def start_of_day(ts: float | None = None) -> float:
    d = datetime.fromtimestamp(ts if ts is not None else now())
    return datetime(d.year, d.month, d.day).timestamp()


def next_midnight(ts: float | None = None) -> float:
    return start_of_day(ts) + 86400


@dataclass
class Job:
    id: int
    canonical_url: str
    url: str
    apply_url: str | None
    source: str
    company: str | None
    title: str | None
    location: str | None
    role_type: str | None
    ats: str | None
    external_id: str | None
    dedupe_key: str | None
    status: str
    priority: int
    attempts: int
    next_attempt_at: float
    last_error: str | None
    description: str | None
    posted_at: str | None
    created_at: float
    updated_at: float
    submitted_at: float | None

    @property
    def target_url(self) -> str:
        return self.apply_url or self.url

    @property
    def label(self) -> str:
        return f"#{self.id} {self.company or '?'} – {self.title or '?'}"


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(SCHEMA)
            self._conn.execute("INSERT OR IGNORE INTO kv(key, value) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
        if self.path != ":memory:":
            Path(self.path).chmod(0o600)

    # ----- low level ----------------------------------------------------
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----- kv -------------------------------------------------------------
    def kv_get(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else default

    def kv_set(self, key: str, value: str) -> None:
        self.execute("INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def kv_delete(self, key: str) -> None:
        self.execute("DELETE FROM kv WHERE key=?", (key,))

    # ----- control state ------------------------------------------------
    def is_paused(self) -> bool:
        return self.kv_get("paused", "0") == "1"

    def set_paused(self, paused: bool) -> None:
        self.kv_set("paused", "1" if paused else "0")
        self.log_event(None, "control", "paused" if paused else "resumed")

    # ----- jobs ----------------------------------------------------------
    @staticmethod
    def _job(row: sqlite3.Row | None) -> Job | None:
        return Job(**dict(row)) if row else None

    def add_job(
        self,
        *,
        canonical_url: str,
        url: str,
        source: str,
        company: str | None = None,
        title: str | None = None,
        location: str | None = None,
        role_type: str | None = None,
        ats: str | None = None,
        external_id: str | None = None,
        dedupe_key: str | None = None,
        apply_url: str | None = None,
        description: str | None = None,
        posted_at: str | None = None,
        status: JobStatus = JobStatus.QUEUED,
        priority: int = 0,
    ) -> tuple[Job, bool]:
        """Insert a job. Returns (job, created). Existing canonical URLs are never re-added."""
        with self.tx() as c:
            row = c.execute("SELECT * FROM jobs WHERE canonical_url=?", (canonical_url,)).fetchone()
            if row:
                return self._job(row), False  # type: ignore[return-value]
            ts = now()
            cur = c.execute(
                """INSERT INTO jobs(canonical_url, url, apply_url, source, company, title, location, role_type, ats,
                   external_id, dedupe_key, status, priority, description, posted_at, created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (canonical_url, url, apply_url, source, company, title, location, role_type, ats, external_id,
                 dedupe_key, str(status), priority, description, posted_at, ts, ts),
            )
            job = self._job(c.execute("SELECT * FROM jobs WHERE id=?", (cur.lastrowid,)).fetchone())
        self.log_event(job.id, "discovered", f"{source}: {company} – {title}", {"url": url})  # type: ignore[union-attr]
        return job, True  # type: ignore[return-value]

    def get_job(self, job_id: int) -> Job | None:
        return self._job(self.query_one("SELECT * FROM jobs WHERE id=?", (job_id,)))

    def find_job_by_canonical(self, canonical_url: str) -> Job | None:
        return self._job(self.query_one("SELECT * FROM jobs WHERE canonical_url=?", (canonical_url,)))

    def find_jobs_by_dedupe(self, dedupe_key: str, exclude_id: int | None = None) -> list[Job]:
        rows = self.query("SELECT * FROM jobs WHERE dedupe_key=? AND id != ?", (dedupe_key, exclude_id or -1))
        return [self._job(r) for r in rows]  # type: ignore[misc]

    def update_job(self, job_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = now()
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = [str(v) if isinstance(v, JobStatus) else v for v in fields.values()]
        self.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*vals, job_id))

    def set_status(self, job_id: int, status: JobStatus, message: str = "", **extra: Any) -> None:
        if status == JobStatus.SUBMITTED:
            extra.setdefault("submitted_at", now())
        self.update_job(job_id, status=str(status), **extra)
        self.log_event(job_id, "status", f"{status}" + (f": {message}" if message else ""))

    def claim_next_job(self) -> Job | None:
        """Atomically move the next runnable job to in_progress. Approved jobs go first."""
        with self.tx() as c:
            row = c.execute(
                """SELECT * FROM jobs WHERE status IN ('approved', 'queued') AND next_attempt_at <= ?
                   ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END, priority DESC, created_at ASC LIMIT 1""",
                (now(),),
            ).fetchone()
            if not row:
                return None
            c.execute(
                "UPDATE jobs SET status='in_progress', attempts=attempts+1, updated_at=? WHERE id=?",
                (now(), row["id"]),
            )
            # remember whether this run is the post-approval submit run
            c.execute(
                "INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"job:{row['id']}:claimed_from", row["status"]),
            )
            return self._job(c.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    def recover_interrupted(self) -> int:
        """After a crash: anything left in_progress goes back to its previous runnable state."""
        rows = self.query("SELECT id FROM jobs WHERE status='in_progress'")
        for r in rows:
            prev = self.kv_get(f"job:{r['id']}:claimed_from", "queued")
            self.set_status(r["id"], JobStatus(prev if prev in ("approved", "queued") else "queued"), "recovered after interruption")
        return len(rows)

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[Job]:
        if status:
            rows = self.query("SELECT * FROM jobs WHERE status=? ORDER BY updated_at DESC LIMIT ?", (status, limit))
        else:
            rows = self.query("SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,))
        return [self._job(r) for r in rows]  # type: ignore[misc]

    def status_counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self.query("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}

    def submitted_today(self) -> int:
        row = self.query_one(
            "SELECT COUNT(*) n FROM jobs WHERE status IN ('submitted','dry_run_complete') AND updated_at >= ?",
            (start_of_day(),),
        )
        return int(row["n"]) if row else 0

    def has_submitted_duplicate(self, job: Job) -> Job | None:
        """Another job with the same dedupe key that was submitted or is in flight."""
        if not job.dedupe_key:
            return None
        for other in self.find_jobs_by_dedupe(job.dedupe_key, exclude_id=job.id):
            if other.status in ("submitted", "in_progress", "waiting_approval", "approved", "waiting_input", "waiting_human"):
                return other
        return None

    # ----- events ------------------------------------------------------
    def log_event(self, job_id: int | None, kind: str, message: str = "", data: dict | None = None) -> None:
        self.execute(
            "INSERT INTO events(job_id, ts, kind, message, data) VALUES(?,?,?,?,?)",
            (job_id, now(), kind, message[:2000], json.dumps(data) if data else None),
        )

    def events_for(self, job_id: int) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM events WHERE job_id=? ORDER BY ts", (job_id,))

    # ----- questions ---------------------------------------------------------
    def add_question(self, job_id: int, question_norm: str, label: str, kind: str, options: list[str],
                     category: str, reason: str = "", suggestion: str | None = None) -> int | None:
        """Returns the new question id, or None if it was already pending/answered for this job."""
        try:
            cur = self.execute(
                """INSERT INTO questions(job_id, question_norm, label, kind, options, category, reason, suggestion, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (job_id, question_norm, label, kind, json.dumps(options), category, reason, suggestion, now()),
            )
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None

    def get_question(self, qid: int) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM questions WHERE id=?", (qid,))

    def pending_questions(self, job_id: int | None = None) -> list[sqlite3.Row]:
        if job_id is None:
            return self.query("SELECT * FROM questions WHERE status='pending' ORDER BY created_at")
        return self.query("SELECT * FROM questions WHERE status='pending' AND job_id=? ORDER BY created_at", (job_id,))

    def unsent_questions(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM questions WHERE status='pending' AND telegram_message_id IS NULL ORDER BY created_at")

    def answer_question(self, qid: int, answer: str, scope: str) -> None:
        self.execute(
            "UPDATE questions SET status='answered', answer=?, scope=?, answered_at=? WHERE id=?",
            (answer, scope, now(), qid),
        )

    def job_answers(self, job_id: int) -> dict[str, str]:
        rows = self.query("SELECT question_norm, answer FROM questions WHERE job_id=? AND status='answered'", (job_id,))
        return {r["question_norm"]: r["answer"] for r in rows}

    # ----- approvals ------------------------------------------------------
    @staticmethod
    def payload_hash(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def create_approval(self, job_id: int, payload: dict) -> int:
        self.execute("UPDATE approvals SET status='superseded' WHERE job_id=? AND status='pending'", (job_id,))
        cur = self.execute(
            "INSERT INTO approvals(job_id, payload, payload_hash, created_at) VALUES(?,?,?,?)",
            (job_id, json.dumps(payload), self.payload_hash(payload), now()),
        )
        return cur.lastrowid  # type: ignore[return-value]

    def get_approval(self, approval_id: int) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM approvals WHERE id=?", (approval_id,))

    def latest_approval(self, job_id: int) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM approvals WHERE job_id=? ORDER BY id DESC LIMIT 1", (job_id,))

    def decide_approval(self, approval_id: int, approved: bool) -> sqlite3.Row | None:
        row = self.get_approval(approval_id)
        if not row or row["status"] != "pending":
            return None
        self.execute(
            "UPDATE approvals SET status=?, decided_at=? WHERE id=?",
            ("approved" if approved else "rejected", now(), approval_id),
        )
        job_id = row["job_id"]
        if approved:
            self.set_status(job_id, JobStatus.APPROVED, "approved by you", next_attempt_at=0)
        else:
            self.set_status(job_id, JobStatus.REJECTED, "rejected by you")
        return self.get_approval(approval_id)

    def unsent_approvals(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM approvals WHERE status='pending' AND telegram_message_id IS NULL")

    # ----- usage ---------------------------------------------------------------
    def record_usage(self, *, provider: str, model: str | None, purpose: str, job_id: int | None,
                     prompt_chars: int, output_chars: int, duration_ms: int, success: bool,
                     prompt_tokens: int | None = None, completion_tokens: int | None = None,
                     cached: bool = False, error: str | None = None) -> None:
        self.execute(
            """INSERT INTO llm_usage(ts, provider, model, purpose, job_id, prompt_chars, output_chars, prompt_tokens,
               completion_tokens, duration_ms, success, cached, error) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), provider, model, purpose, job_id, prompt_chars, output_chars, prompt_tokens, completion_tokens,
             duration_ms, int(success), int(cached), (error or "")[:500] or None),
        )

    def usage_count(self, provider: str, since: float, *, billable_only: bool = True) -> int:
        sql = "SELECT COUNT(*) n FROM llm_usage WHERE provider=? AND ts>=?"
        if billable_only:
            sql += " AND cached=0"
        row = self.query_one(sql, (provider, since))
        return int(row["n"]) if row else 0

    # ----- generation cache ---------------------------------------------------
    def cache_get(self, key: str, max_age_s: float | None = None) -> str | None:
        row = self.query_one("SELECT value, created_at FROM gen_cache WHERE key=?", (key,))
        if not row:
            return None
        if max_age_s is not None and now() - row["created_at"] > max_age_s:
            return None
        return row["value"]

    def cache_set(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO gen_cache(key, value, created_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, created_at=excluded.created_at",
            (key, value, now()),
        )

    # ----- workflow runs ----------------------------------------------------
    def start_run(self, job_id: int, handler: str) -> int:
        cur = self.execute("INSERT INTO workflow_runs(job_id, handler, started_at) VALUES(?,?,?)", (job_id, handler, now()))
        return cur.lastrowid  # type: ignore[return-value]

    def end_run(self, run_id: int, outcome: str, detail: str = "") -> None:
        self.execute("UPDATE workflow_runs SET ended_at=?, outcome=?, detail=? WHERE id=?", (now(), outcome, detail[:1000], run_id))

    def runs_since(self, since: float) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM workflow_runs WHERE started_at>=? ORDER BY started_at", (since,))


def backoff_time(attempts: int, base_s: float = 300) -> float:
    return now() + min(base_s * (2 ** max(attempts - 1, 0)), 6 * 3600)


def fmt_ts(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def days_ago(n: int) -> float:
    return (datetime.now() - timedelta(days=n)).timestamp()
