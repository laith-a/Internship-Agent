"""Cloud writer selection: Codex and/or Claude Code, tried in `cloud.order`.

A provider is skipped while it is disabled, over its daily cap, or usage-limited (until reset).
If a call fails (limit hit mid-call, timeout, invalid output), the next provider is tried for
the same request. A model deciding that a human must answer is NOT a failure and is not retried
elsewhere, so the second provider never second-guesses the first.
"""

from __future__ import annotations

import logging
from typing import Any

from core.config import Settings
from core.interfaces import JobContext, QuestionIn

log = logging.getLogger(__name__)


class FallbackWriter:
    def __init__(self, writers: list[Any]):
        self.writers = writers

    @property
    def providers(self) -> list[str]:
        return [w.provider for w in self.writers]

    def available(self) -> bool:
        return any(w.available() for w in self.writers)

    def status(self) -> dict[str, Any]:
        return {w.provider: w.status() for w in self.writers}

    async def answer_questions(self, questions: list[QuestionIn], job: JobContext, candidate: dict[str, Any], *,
                               job_id: int | None = None) -> dict[str, str | None]:
        result: dict[str, str | None] = {q["id"]: None for q in questions}
        for w in self.writers:
            if not w.available():
                continue
            out = await w.answer_questions(questions, job, candidate, job_id=job_id)
            if not getattr(w, "last_call_failed", False):
                return out
            log.info("%s failed; trying the next cloud writer", w.provider)
        return result

    async def cover_letter(self, job: JobContext, candidate: dict[str, Any], *, job_id: int | None = None) -> str | None:
        for w in self.writers:
            if not w.available():
                continue
            text = await w.cover_letter(job, candidate, job_id=job_id)
            if text or not getattr(w, "last_call_failed", False):
                return text
            log.info("%s failed; trying the next cloud writer", w.provider)
        return None


def build_cloud_writer(settings: Settings, db: Any, profile: Any) -> FallbackWriter | None:
    """Writers for the enabled providers in `cloud.order`; None when none is enabled."""
    writers: list[Any] = []
    for name in dict.fromkeys(settings.cloud.order):  # de-duplicate, keep order
        if name == "codex" and settings.codex.enabled:
            from agents.codex import CodexWriter

            writers.append(CodexWriter(settings, db, profile))
        elif name == "claude_code" and settings.claude_code.enabled:
            from agents.claude_code import ClaudeCodeWriter

            writers.append(ClaudeCodeWriter(settings, db, profile))
    return FallbackWriter(writers) if writers else None
