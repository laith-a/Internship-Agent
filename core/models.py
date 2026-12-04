"""Shared value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class JobStatus(StrEnum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    WAITING_INPUT = "waiting_input"  # missing answers requested via Telegram
    WAITING_APPROVAL = "waiting_approval"
    APPROVED = "approved"  # approved, waiting for a browser slot to submit
    WAITING_HUMAN = "waiting_human"  # MFA, CAPTCHA, login, legal certification
    SUBMITTED = "submitted"
    DRY_RUN_COMPLETE = "dry_run_complete"
    FAILED = "failed"
    SKIPPED = "skipped"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"  # you rejected it
    BLOCKED = "blocked"  # robots.txt / access restriction


ACTIVE_STATUSES = {JobStatus.QUEUED, JobStatus.IN_PROGRESS, JobStatus.APPROVED}
WAITING_STATUSES = {JobStatus.WAITING_INPUT, JobStatus.WAITING_APPROVAL, JobStatus.WAITING_HUMAN}
TERMINAL_STATUSES = {
    JobStatus.SUBMITTED,
    JobStatus.DRY_RUN_COMPLETE,
    JobStatus.FAILED,
    JobStatus.SKIPPED,
    JobStatus.DUPLICATE,
    JobStatus.REJECTED,
    JobStatus.BLOCKED,
}


class FieldKind(StrEnum):
    TEXT = "text"
    TEXTAREA = "textarea"
    EMAIL = "email"
    TEL = "tel"
    URL = "url"
    NUMBER = "number"
    DATE = "date"
    SELECT = "select"
    COMBOBOX = "combobox"  # custom dropdown / typeahead
    RADIO = "radio"
    CHECKBOX = "checkbox"  # single checkbox (boolean)
    CHECKBOX_GROUP = "checkbox_group"  # multi-select checkboxes
    FILE = "file"
    PASSWORD = "password"


@dataclass
class FormField:
    ref: str  # opaque handle the page adapter understands (e.g. data-ia-ref value)
    label: str
    kind: FieldKind
    required: bool = False
    options: list[str] = field(default_factory=list)
    name: str = ""  # html name / id / automation id
    max_length: int | None = None
    current_value: str = ""
    frame: int = 0  # index into page.frames
    hint: str = ""  # description / helper text

    @property
    def is_choice(self) -> bool:
        return self.kind in (FieldKind.SELECT, FieldKind.COMBOBOX, FieldKind.RADIO, FieldKind.CHECKBOX_GROUP)

    def signature(self) -> str:
        return f"{self.label}|{self.kind}|{'/'.join(self.options)}"


class AnswerSource(StrEnum):
    PROFILE = "profile"
    BANK = "bank"
    RULE = "rule"
    LOCAL_LLM = "local_llm"
    CODEX = "codex"
    USER = "user"
    FILE = "file"


@dataclass
class Answer:
    value: str | list[str] | bool
    source: AnswerSource
    confidence: float = 1.0
    note: str = ""

    @property
    def display(self) -> str:
        if isinstance(self.value, list):
            return ", ".join(self.value)
        return str(self.value)


class QuestionCategory(StrEnum):
    PERSONAL = "personal"  # a personal fact we do not have
    ROUTINE = "routine"  # can be derived from the profile
    COMPLEX = "complex"  # free-text writing / reasoning
    LEGAL = "legal"  # certifications, signatures, consent
    WORK_AUTH = "work_auth"
    EEO = "eeo"
    UNKNOWN = "unknown"


@dataclass
class PendingQuestion:
    field: FormField
    category: QuestionCategory
    reason: str = ""
    suggestion: str | None = None
