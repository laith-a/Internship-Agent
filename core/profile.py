"""Applicant profile: the ONLY source of personal facts.

Fields left empty (null) are treated as unknown: the agent asks you through Telegram
instead of guessing. Work authorization and sponsorship fields are never inferred.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from core.config import Settings


class Location(BaseModel):
    city: str | None = None
    state: str | None = None  # full name or 2-letter code
    country: str | None = None
    postal_code: str | None = None
    street_address: str | None = None


class Personal(BaseModel):
    first_name: str | None = None
    last_name: str | None = None
    preferred_name: str | None = None
    pronouns: str | None = None
    email: str | None = None
    phone: str | None = None
    phone_country_code: str | None = None
    location: Location = Field(default_factory=Location)
    linkedin: str | None = None
    github: str | None = None
    portfolio: str | None = None
    website: str | None = None

    @property
    def full_name(self) -> str | None:
        if self.first_name and self.last_name:
            return f"{self.first_name} {self.last_name}"
        return None


class Education(BaseModel):
    school: str | None = None
    degree: str | None = None  # e.g. "Bachelor of Science"
    major: str | None = None
    minor: str | None = None
    gpa: str | None = None
    start_date: str | None = None  # YYYY-MM
    graduation_date: str | None = None  # YYYY-MM

    @property
    def graduation_year(self) -> str | None:
        return self.graduation_date[:4] if self.graduation_date else None


class WorkAuthorization(BaseModel):
    # None = unknown -> always ask. These are never guessed by any model.
    authorized_to_work_us: bool | None = None
    requires_sponsorship_now: bool | None = None
    requires_sponsorship_future: bool | None = None
    citizenship_status: str | None = None
    over_18: bool | None = None


class EEO(BaseModel):
    # Voluntary self-identification. Defaults decline; set explicit values if you want to share.
    gender: str = "Decline to self-identify"
    race: str = "Decline to self-identify"
    hispanic_latino: str = "Decline to self-identify"
    veteran: str = "I don't wish to answer"
    disability: str = "I do not want to answer"
    sexual_orientation: str = "Decline to self-identify"
    transgender: str = "Decline to self-identify"


class Preferences(BaseModel):
    earliest_start_date: str | None = None
    willing_to_relocate: bool | None = None
    work_models: list[str] = Field(default_factory=lambda: ["onsite", "hybrid", "remote"])
    desired_salary: str | None = None
    how_did_you_hear: str = "Job board"
    previously_employed_by: list[str] = Field(default_factory=list)  # companies you have worked for


class Resumes(BaseModel):
    swe: str | None = "resumes/swe.pdf"
    pm: str | None = "resumes/pm.pdf"
    default: str = "swe"


class Profile(BaseModel):
    personal: Personal = Field(default_factory=Personal)
    education: list[Education] = Field(default_factory=list)
    work_authorization: WorkAuthorization = Field(default_factory=WorkAuthorization)
    eeo: EEO = Field(default_factory=EEO)
    preferences: Preferences = Field(default_factory=Preferences)
    resumes: Resumes = Field(default_factory=Resumes)
    current_company: str | None = None
    skills: list[str] = Field(default_factory=list)
    # Truthful background facts used to draft written answers / cover letters (no contact details here).
    background_facts: list[str] = Field(default_factory=list)
    # Separate summaries per role type, shared with Codex for writing tasks.
    swe_summary: str | None = None
    pm_summary: str | None = None

    @property
    def primary_education(self) -> Education:
        return self.education[0] if self.education else Education()

    def resume_path(self, role_type: str, settings: Settings) -> Path | None:
        chosen = getattr(self.resumes, role_type, None) or getattr(self.resumes, self.resumes.default, None)
        if not chosen:
            return None
        p = settings.resolve(chosen)
        return p if p.exists() else None

    def codex_safe_context(self, role_type: str) -> dict:
        """The minimum needed for writing tasks. No email, phone, address, links, EEO or work-auth data."""
        edu = self.primary_education
        return {
            "first_name": self.personal.preferred_name or self.personal.first_name,
            "school": edu.school,
            "degree": edu.degree,
            "major": edu.major,
            "graduation": edu.graduation_date,
            "skills": self.skills[:30],
            "summary": (self.pm_summary if role_type == "pm" else self.swe_summary) or "",
            "facts": self.background_facts[:25],
        }

    def sensitive_values(self) -> list[str]:
        """Personal values that must never be sent to Codex."""
        p = self.personal
        vals = [p.email, p.phone, p.location.street_address, p.location.postal_code, p.linkedin, p.github,
                p.portfolio, p.website, p.last_name]
        return [v for v in vals if v and len(v) >= 3]


def load_profile(settings: Settings, path: Path | None = None, facts_path: Path | None = None) -> Profile:
    """preferences.txt (YAML syntax) + resumes/candidate_facts.json (skills, summaries, background facts)."""
    path = path or settings.resolve(settings.profile_path)
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain 'key: value' YAML mappings")
    facts_path = facts_path or settings.candidate_facts_path
    if facts_path.exists():
        facts = json.loads(facts_path.read_text() or "{}")
        for key in ("skills", "background_facts", "swe_summary", "pm_summary", "current_company"):
            if key in facts and not data.get(key):
                data[key] = facts[key]
    return Profile.model_validate(data)


def save_profile(profile: Profile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(profile.model_dump(), sort_keys=False, allow_unicode=True))
    path.chmod(0o600)
