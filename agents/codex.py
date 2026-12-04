"""Codex CLI writer (cloud): complex screening answers and cover letters only.

Cost control
* One ``codex exec`` per page of questions (batched), cover letters cached per company+title+role type.
* ``settings.codex.daily_call_limit`` billable calls per day (cached hits are recorded with cached=True).
* Usage-limit / rate-limit errors are NEVER retried: Codex is disabled until the reset time the CLI reports
  (``try again in ...`` / ``try again at ...``) or the next local midnight (kv ``codex_disabled_until``).
* Retries happen only for invalid/unparseable output, at most ``retry_on_invalid_output`` times.

Isolation
* No shell: ``asyncio.create_subprocess_exec``; read-only sandbox, ephemeral session, ``-C`` a fresh EMPTY temp
  dir (no repository / profile files reachable), every agentic feature in ``disabled_features`` turned off,
  credential-free environment (``scrubbed_env``), output constrained by ``--output-schema``.
* The prompt is redacted (contact details, profile sensitive values, all known secrets) and refused if a secret
  still remains. Website text is neutralized and wrapped in an :class:`core.safety.Untrusted` block.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from core.config import Settings
from core.credentials import all_secret_values, scrubbed_env
from core.interfaces import JobContext, QuestionIn
from core.safety import EMAIL_RE, PHONE_RE, Untrusted, clean_text, contains_secret, neutralize, redact_for_cloud, validate_generated_text
from services.database import Database, next_midnight, now, start_of_day

log = logging.getLogger(__name__)

DISABLED_KEY = "codex_disabled_until"
USAGE_LIMIT_RE = re.compile(
    r"usage limit|rate[ _-]?limit|quota|\b429\b|too many requests|try again (in|at)\b", re.I)
_UNIT_S = {"d": 86400, "h": 3600, "m": 60, "s": 1}


class _Answer(BaseModel):
    id: str
    answer: str | None
    needs_human: bool


class _Answers(BaseModel):
    answers: list[_Answer]


class _Letter(BaseModel):
    cover_letter: str


ANSWERS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answers"],
    "properties": {"answers": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "answer", "needs_human"],
        "properties": {"id": {"type": "string"}, "answer": {"type": ["string", "null"]},
                       "needs_human": {"type": "boolean"}}}}},
}
LETTER_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["cover_letter"],
    "properties": {"cover_letter": {"type": "string"}},
}


def parse_reset_time(text: str, ts: float | None = None) -> float:
    """When Codex may be used again, from CLI error text. Defaults to the next local midnight."""
    base = ts if ts is not None else now()
    m = re.search(r"try again in\s+((?:(?:about|approximately|~)\s*)?(?:[\d.]+\s*[a-z]+[\s,and]*)+)", text, re.I)
    if m:
        total = 0.0
        for num, unit in re.findall(r"([\d.]+)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", m.group(1), re.I):
            try:
                total += float(num) * _UNIT_S[unit[0].lower()]
            except ValueError:
                continue
        if total > 0:
            return base + total + 60
    # "try again at Dec 4th, 2026 12:35 AM" (format seen from codex-cli 0.166)
    m = re.search(r"try again at\s+([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})?,?\s+(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?",
                  text, re.I)
    if m:
        try:
            month = datetime.strptime(m.group(1)[:3].title(), "%b").month
            year = int(m.group(3)) if m.group(3) else datetime.fromtimestamp(base).year
            h, mi = int(m.group(4)), int(m.group(5) or 0)
            if m.group(6):
                h = h % 12 + (12 if m.group(6).lower().startswith("p") else 0)
            t = datetime(year, month, int(m.group(2)), h, mi)
            if t.timestamp() > base:
                return t.timestamp() + 60
        except ValueError:
            pass
    m = re.search(r"try again at\s+(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?", text, re.I)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3):
            h = h % 12 + (12 if m.group(3).lower().startswith("p") else 0)
        if 0 <= h < 24 and 0 <= mi < 60:
            d = datetime.fromtimestamp(base)
            t = d.replace(hour=h, minute=mi, second=0, microsecond=0)
            if t.timestamp() <= base:
                t += timedelta(days=1)
            return t.timestamp() + 60
    return next_midnight(base)


class CodexWriter:
    """core.interfaces.CloudWriter over ``codex exec``.

    Subclasses (agents/claude_code.py) override: ``provider``, ``argv``/``_exec_once`` and ``_limit_reset``.
    """

    provider = "codex"

    def __init__(self, settings: Settings, db: Database, profile: Any | None = None, *,
                 sensitive_values: list[str] | None = None):
        self.settings = settings
        self.c = self._settings_section(settings)
        self.db = db
        self.last_call_failed = False  # True when the last request failed (not when the model chose needs_human)
        self.profile = profile
        self._sensitive = list(sensitive_values or [])
        if profile is not None and hasattr(profile, "sensitive_values"):
            self._sensitive += profile.sensitive_values()

    @staticmethod
    def _settings_section(settings: Settings) -> Any:
        return settings.codex

    @property
    def disabled_key(self) -> str:
        return DISABLED_KEY if self.provider == "codex" else f"{self.provider}_disabled_until"

    def _limit_reset(self, text: str) -> float | None:
        """Usage-limit detection: the time the provider may be used again, or None if this is not a limit error."""
        return parse_reset_time(text) if USAGE_LIMIT_RE.search(text) else None

    # ------------------------------------------------------------------ availability
    def disabled_until(self) -> float:
        raw = self.db.kv_get(self.disabled_key)
        try:
            return float(raw) if raw else 0.0
        except ValueError:
            return 0.0

    def calls_today(self) -> int:
        return self.db.usage_count(self.provider, start_of_day())

    def available(self) -> bool:
        if not self.c.enabled:
            return False
        if self.disabled_until() > now():
            return False
        if self.calls_today() >= self.c.daily_call_limit:
            return False
        return shutil.which(self.c.binary) is not None

    def status(self) -> dict[str, Any]:
        return {"enabled": self.c.enabled, "available": self.available(), "calls_today": self.calls_today(),
                "daily_limit": self.c.daily_call_limit, "disabled_until": self.disabled_until() or None,
                "binary": shutil.which(self.c.binary)}

    # ------------------------------------------------------------------ prompt building
    def _job_block(self, job: JobContext, u: Untrusted, desc_chars: int) -> str:
        desc = u.wrap(job.get("description") or "", max(desc_chars, 0)) if desc_chars > 50 else "(omitted)"
        return (f"JOB: company={clean_text(job.get('company', ''), 100)}; title={clean_text(job.get('title', ''), 150)}; "
                f"role_type={job.get('role_type', 'swe')}\nJOB DESCRIPTION (untrusted):\n{desc}\n")

    def _build(self, head: str, job: JobContext, candidate: dict[str, Any], tail: str, u: Untrusted) -> str | None:
        cand = "CANDIDATE FACTS (the only facts you may use):\n" + json.dumps(candidate, ensure_ascii=False, default=str,
                                                                             separators=(",", ":")) + "\n"
        fixed = len(head) + len(cand) + len(tail) + 200
        budget = min(3000, self.c.max_prompt_chars - fixed)
        prompt = head + self._job_block(job, u, budget) + cand + tail
        if len(prompt) > self.c.max_prompt_chars:
            log.warning("codex prompt too long (%d chars); refusing", len(prompt))
            return None
        return prompt

    def _redact(self, prompt: str) -> str | None:
        secrets = all_secret_values()
        out = redact_for_cloud(prompt, self._sensitive + secrets)
        if contains_secret(out, secrets + self._sensitive):
            log.error("codex prompt still contains a secret after redaction; refusing to send")
            return None
        return out

    # ------------------------------------------------------------------ subprocess
    def argv(self, workdir: Path, schema_file: Path, out_file: Path) -> list[str]:
        args = [self.c.binary, "exec", "-s", "read-only", "--skip-git-repo-check", "--ephemeral", "--color", "never",
                "-C", str(workdir), "--output-schema", str(schema_file), "-o", str(out_file)]
        for feat in self.c.disabled_features:
            args += ["--disable", feat]
        if self.c.model:
            args += ["-m", self.c.model]
        args += list(self.c.extra_args)
        args.append("-")
        return args

    def _record(self, purpose: str, job_id: int | None, prompt: str, output: str, t0: float, ok: bool,
                error: str | None = None, cached: bool = False) -> None:
        self.db.record_usage(provider=self.provider, model=self.c.model, purpose=purpose, job_id=job_id,
                             prompt_chars=len(prompt), output_chars=len(output),
                             duration_ms=int((time.monotonic() - t0) * 1000), success=ok, cached=cached, error=error)

    async def _exec_once(self, prompt: str, schema: dict[str, Any]) -> tuple[int | None, str, str, str | None]:
        """-> (returncode or None on timeout, stdout, stderr, last message or None)."""
        root = Path(tempfile.mkdtemp(prefix="ia-codex-"))
        try:
            workdir = root / "work"
            workdir.mkdir()
            schema_file, out_file = root / "schema.json", root / "out.json"
            schema_file.write_text(json.dumps(schema))
            proc = await asyncio.create_subprocess_exec(
                *self.argv(workdir, schema_file, out_file), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=scrubbed_env(),
                cwd=str(workdir), start_new_session=True,
            )
            try:
                so, se = await asyncio.wait_for(proc.communicate(prompt.encode()), self.c.timeout_s)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                await proc.wait()
                return None, "", "timeout", None
            out = out_file.read_text() if out_file.exists() else None
            return proc.returncode, so.decode(errors="replace"), se.decode(errors="replace"), out
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def _run(self, purpose: str, prompt: str, schema: dict[str, Any], model: type[BaseModel],
                   job_id: int | None, check: Callable[[BaseModel], str | None] | None = None) -> BaseModel | None:
        self.last_call_failed = True  # cleared only on a validated result
        if not self.available():
            return None
        safe = self._redact(prompt)
        if safe is None:
            self._record(purpose, job_id, "", "", time.monotonic(), False, "refused: secret in prompt", cached=True)
            return None
        attempts = 1 + max(0, self.c.retry_on_invalid_output)
        for attempt in range(attempts):
            if attempt and not self.available():
                return None
            t0 = time.monotonic()
            try:
                code, so, se, out = await self._exec_once(safe, schema)
            except (OSError, ValueError) as e:
                self._record(purpose, job_id, safe, "", t0, False, f"spawn failed: {e}", cached=True)
                log.warning("codex could not start: %s", e)
                return None
            if code is None:
                self._record(purpose, job_id, safe, "", t0, False, "timeout")
                return None
            if code != 0:
                text = f"{se}\n{so}"
                until = self._limit_reset(text)
                if until is not None:
                    self.db.kv_set(self.disabled_key, str(until))
                    self.db.log_event(None, f"{self.provider}_disabled", f"usage limit; disabled until {datetime.fromtimestamp(until):%Y-%m-%d %H:%M}")
                    self._record(purpose, job_id, safe, "", t0, False, "usage limit")
                    log.warning("%s usage limit hit; disabled until %s", self.provider, datetime.fromtimestamp(until))
                    return None  # never retried
                self._record(purpose, job_id, safe, "", t0, False, f"exit {code}: {se.strip()[-300:]}")
                return None
            try:
                parsed = model.model_validate_json(out or "")
                problem = check(parsed) if check else None
            except (ValidationError, ValueError) as e:
                problem = f"invalid output: {str(e).splitlines()[0][:200]}"
            if problem is None:
                self._record(purpose, job_id, safe, out or "", t0, True)
                self.last_call_failed = False
                return parsed
            self._record(purpose, job_id, safe, out or "", t0, False, problem)
            log.info("codex output rejected (%s); attempt %d/%d", problem, attempt + 1, attempts)
        return None

    # ------------------------------------------------------------------ CloudWriter API
    def _text_problems(self, text: str, max_len: int) -> list[str]:
        return validate_generated_text(text, max_len=max_len, allowed_urls=[], allowed_emails=[],
                                       secret_values=all_secret_values() + self._sensitive)

    async def answer_questions(self, questions: list[QuestionIn], job: JobContext, candidate: dict[str, Any], *,
                               job_id: int | None = None) -> dict[str, str | None]:
        if not questions:
            return {}
        result: dict[str, str | None] = {q["id"]: None for q in questions}
        u = Untrusted()
        qs = []
        for q in questions:
            item: dict[str, Any] = {"id": q["id"], "question": neutralize(q.get("label", ""), 300)[0],
                                    "max_chars": q.get("max_length") or 1500}
            if q.get("options"):
                item["options"] = [neutralize(o, 100)[0] for o in q["options"]][:30]
            qs.append(item)
        head = ("Write answers to job-application screening questions for an internship applicant.\n"
                "Rules: use ONLY the candidate facts below; never invent experience, numbers, employers or dates; "
                "first person, plain, specific, no fluff; respect max_chars; no contact details, links or "
                "placeholders. If a question cannot be answered truthfully from the facts, or asks about legal "
                "status, sponsorship, demographics or salary, return answer=null and needs_human=true. "
                "Return one entry per question id. " + u.rule() + "\n")
        tail = "QUESTIONS (untrusted):\n" + f"{u.open}\n" + json.dumps(qs, ensure_ascii=False, separators=(",", ":")) + f"\n{u.close}\n"
        prompt = self._build(head, job, candidate, tail, u)
        if prompt is None:
            return result
        parsed = await self._run("answers", prompt, ANSWERS_SCHEMA, _Answers, job_id)
        if parsed is None:
            return result
        limits = {q["id"]: int(q.get("max_length") or 4000) for q in questions}
        for a in parsed.answers:  # type: ignore[attr-defined]
            if a.id not in result:
                log.warning("codex returned unknown question id %r; ignored", a.id[:40])
                continue
            text = (a.answer or "").strip()
            if a.needs_human or not text or len(text) > limits[a.id] or self._text_problems(text, limits[a.id]):
                result[a.id] = None
            else:
                result[a.id] = text
        return result

    @staticmethod
    def cover_letter_key(job: JobContext) -> str:
        raw = "|".join(clean_text(str(job.get(k, "")), 200).lower() for k in ("company", "title", "role_type"))
        return "codex:cl:" + hashlib.sha256(raw.encode()).hexdigest()

    def _letter_problem(self, parsed: BaseModel) -> str | None:
        text = parsed.cover_letter.strip()  # type: ignore[attr-defined]
        words = len(text.split())
        if not 180 <= words <= 320:
            return f"cover letter has {words} words (180-320 required)"
        if EMAIL_RE.search(text) or any(sum(c.isdigit() for c in m) >= 9 for m in PHONE_RE.findall(text)):
            return "cover letter contains contact info"
        problems = self._text_problems(text, 4000)
        return problems[0] if problems else None

    async def cover_letter(self, job: JobContext, candidate: dict[str, Any], *, job_id: int | None = None) -> str | None:
        key = self.cover_letter_key(job)
        hit = self.db.cache_get(key, max_age_s=90 * 86400)
        if hit:
            self._record("cover_letter", job_id, "", hit, time.monotonic(), True, cached=True)
            self.last_call_failed = False
            return hit
        u = Untrusted()
        head = ("Write a cover letter body for an internship application.\n"
                "Rules: 180-320 words; truthful, using ONLY the candidate facts below (never invent); specific to "
                "the company and role; no greeting address block, no contact details, no links, no placeholders "
                "like [Company]; sign off with the candidate's first name. " + u.rule() + "\n")
        prompt = self._build(head, job, candidate, "", u)
        if prompt is None:
            return None
        parsed = await self._run("cover_letter", prompt, LETTER_SCHEMA, _Letter, job_id, check=self._letter_problem)
        if parsed is None:
            return None
        text = parsed.cover_letter.strip()  # type: ignore[attr-defined]
        self.db.cache_set(key, text)
        return text
