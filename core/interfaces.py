"""Contracts between components. Implementations:

* LocalModel   -> agents/local_llm.py   (Ollama; navigation, form interpretation, routine classification)
* CloudWriter  -> agents/codex.py       (Codex CLI; complex screening answers, cover letters)
* Notifier     -> services/telegram.py  (Telegram; questions, approvals, alerts)

All model inputs that contain website text must be wrapped with core.safety.Untrusted.
All model outputs are JSON validated by the caller before use.
"""

from __future__ import annotations

from typing import Any, Protocol, TypedDict, runtime_checkable


class QuestionIn(TypedDict, total=False):
    id: str  # field ref
    label: str  # untrusted (comes from the page)
    kind: str  # FieldKind value
    options: list[str]  # untrusted
    required: bool
    max_length: int | None


class LocalClassification(TypedDict, total=False):
    id: str
    # routine: answerable from the profile; complex: needs writing/reasoning (Codex);
    # personal: a fact about the applicant we do not have; legal: certification/consent; skip: optional & irrelevant
    category: str
    answer: str | None  # for routine questions only; must be an option label for choice fields
    confidence: float


class JobContext(TypedDict, total=False):
    company: str
    title: str
    role_type: str  # swe | pm
    description: str  # untrusted, truncated


class AgentAction(TypedDict, total=False):
    # Constrained action set for the generic agent. No code, no URLs outside the allowed domain.
    action: str  # click | fill | select | check | upload_resume | scroll | wait | done | need_human
    ref: str  # aria ref from the snapshot, e.g. "e12"
    value: str
    reason: str


@runtime_checkable
class LocalModel(Protocol):
    def available(self) -> bool: ...

    async def classify_questions(
        self, questions: list[QuestionIn], profile_facts: dict[str, Any], job: JobContext, *, job_id: int | None = None
    ) -> list[LocalClassification]: ...

    async def classify_role(self, title: str, description: str, *, job_id: int | None = None) -> dict[str, Any]:
        """-> {"relevant": bool, "role_type": "swe"|"pm"|None}"""
        ...

    async def next_action(
        self, goal: str, snapshot: str, history: list[str], *, job_id: int | None = None
    ) -> AgentAction: ...


@runtime_checkable
class CloudWriter(Protocol):
    def available(self) -> bool:
        """False when disabled, daily limit reached, or usage limit hit (until reset)."""
        ...

    async def answer_questions(
        self, questions: list[QuestionIn], job: JobContext, candidate: dict[str, Any], *, job_id: int | None = None
    ) -> dict[str, str | None]:
        """Batch: one Codex call for all questions. -> {question id: answer or None (needs human)}"""
        ...

    async def cover_letter(self, job: JobContext, candidate: dict[str, Any], *, job_id: int | None = None) -> str | None: ...


@runtime_checkable
class Notifier(Protocol):
    async def notify(self, text: str) -> None: ...

    async def flush_pending(self) -> None:
        """Send unsent questions/approvals from the database."""
        ...
