"""Answer routing: the cheapest trustworthy source wins.

  1. answers you gave for this application         (database)
  2. resume / cover-letter file fields             (deterministic)
  3. profile facts via label rules                 (deterministic, core.field_rules)
  4. permanent answer bank                         (data/answer_bank.json)
  5. local model: classify + routine answers       (Ollama, validated against options/profile)
  6. Codex: complex written answers, ONE batch     (validated, cached)
  7. you, via Telegram                             (questions table)

Never-guess rule: work authorization, sponsorship, legal certifications, EEO, salary and prior
employment are answered only from the profile or by you. Models are never asked about them.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core import field_rules as fr
from core.config import Settings
from core.credentials import all_secret_values
from core.interfaces import CloudWriter, JobContext, LocalModel, QuestionIn
from core.models import Answer, AnswerSource, FieldKind, FormField, PendingQuestion, QuestionCategory
from core.profile import Profile
from core.safety import validate_generated_text
from services.answer_bank import AnswerBank, normalize_question, options_signature
from services.database import Database, Job

log = logging.getLogger(__name__)

LONG_TEXT_MIN = 200  # textareas / free-text with no rule -> "complex" unless the local model says otherwise


@dataclass
class ResolveResult:
    answers: dict[str, Answer] = field(default_factory=dict)  # field ref -> answer
    pending: list[PendingQuestion] = field(default_factory=list)  # required, unanswerable
    skipped: list[FormField] = field(default_factory=list)  # optional, left blank

    @property
    def complete(self) -> bool:
        return not self.pending

    def used_models(self) -> bool:
        return any(a.source in (AnswerSource.LOCAL_LLM, AnswerSource.CODEX) for a in self.answers.values())


def question_key(f: FormField) -> str:
    return normalize_question(f.label or f.name)


class Router:
    def __init__(self, settings: Settings, db: Database, profile: Profile, bank: AnswerBank,
                 local: LocalModel | None = None, codex: CloudWriter | None = None):
        self.settings = settings
        self.db = db
        self.profile = profile
        self.bank = bank
        self.local = local
        self.codex = codex

    # ------------------------------------------------------------------
    def job_context(self, job: Job) -> JobContext:
        return JobContext(company=job.company or "", title=job.title or "", role_type=job.role_type or "swe",
                          description=(job.description or "")[:3000])

    def _cached_job_answers(self, job: Job) -> dict[str, str]:
        raw = self.db.kv_get(f"job:{job.id}:answers")
        return json.loads(raw) if raw else {}

    def remember(self, job: Job, result: ResolveResult, fields: list[FormField]) -> None:
        """Persist model-generated answers per job so the post-approval run fills identical values."""
        cache = self._cached_job_answers(job)
        by_ref = {f.ref: f for f in fields}
        for ref, a in result.answers.items():
            f = by_ref.get(ref)
            if f is None or a.source not in (AnswerSource.LOCAL_LLM, AnswerSource.CODEX, AnswerSource.FILE):
                continue
            cache[question_key(f)] = json.dumps({"v": a.value, "s": str(a.source)})
        self.db.kv_set(f"job:{job.id}:answers", json.dumps(cache))

    # ------------------------------------------------------------------
    async def resolve(self, fields: list[FormField], job: Job, *, resume: Path | None,
                      cover_letter: Path | None = None) -> ResolveResult:
        res = ResolveResult()
        user_answers = self.db.job_answers(job.id)
        cached = self._cached_job_answers(job)
        unresolved: list[tuple[FormField, str | None]] = []

        for f in fields:
            key = question_key(f)
            canon = fr.classify_label(f)

            # 1. your answers for this application
            if key in user_answers:
                v = self._fit(f, user_answers[key])
                if v is not None:
                    res.answers[f.ref] = Answer(v, AnswerSource.USER)
                    continue
            # 2. files
            if f.kind == FieldKind.FILE:
                self._resolve_file(f, canon, res, resume, cover_letter, cached)
                continue
            if f.kind == FieldKind.PASSWORD:
                continue  # credentials are handled by handler code, never by the router
            # 1b. answers generated earlier for this job (approval re-run)
            if key in cached:
                c = json.loads(cached[key])
                res.answers[f.ref] = Answer(c["v"], AnswerSource(c["s"]))
                continue
            # 3. profile rules
            if canon == "legal_cert":
                res.pending.append(PendingQuestion(f, QuestionCategory.LEGAL, "legal certification needs your explicit consent"))
                continue
            if canon:
                pv = fr.profile_value(canon, f, self.profile, company=job.company)
                v = fr.render_value(pv, f)
                if v is not None:
                    res.answers[f.ref] = Answer(v, AnswerSource.PROFILE)
                    continue
                if canon in fr.NEVER_LLM_KEYS:
                    # try the bank (you may have saved it permanently), else ask
                    if self._from_bank(f, res):
                        continue
                    if not f.required and canon in fr.EEO_KEYS:
                        res.skipped.append(f)
                        continue
                    cat = QuestionCategory.EEO if canon in fr.EEO_KEYS else (
                        QuestionCategory.WORK_AUTH if canon in ("work_auth", "sponsorship", "citizenship") else QuestionCategory.PERSONAL)
                    if f.required:
                        res.pending.append(PendingQuestion(f, cat, f"profile has no value for '{canon}'"))
                    else:
                        res.skipped.append(f)
                    continue
            # 4. answer bank
            if self._from_bank(f, res):
                continue
            # keep what the site prefilled (e.g. parsed from the resume) for optional fields
            if f.current_value and not f.required:
                res.skipped.append(f)
                continue
            unresolved.append((f, canon))

        if unresolved:
            await self._resolve_with_models(unresolved, job, res)
        return res

    # ------------------------------------------------------------------
    def _fit(self, f: FormField, value: str) -> str | bool | None:
        if f.kind == FieldKind.CHECKBOX:
            return value.strip().lower() in ("yes", "true", "1", "checked", "agree", "i agree")
        if f.is_choice and f.options:
            if f.kind == FieldKind.CHECKBOX_GROUP and "|" in value:
                picks = [fr.match_option(v, f.options, threshold=0.9) for v in value.split("|")]
                return "|".join(p for p in picks if p) or None
            return fr.match_option(value, f.options, threshold=0.75)
        return value

    def _from_bank(self, f: FormField, res: ResolveResult) -> bool:
        entry = self.bank.lookup(f.label, f.options if f.is_choice else None)
        if not entry:
            return False
        v = self._fit(f, entry.answer)
        if v is None:
            return False
        res.answers[f.ref] = Answer(v, AnswerSource.BANK)
        self.bank.mark_used(entry)
        return True

    def _resolve_file(self, f: FormField, canon: str | None, res: ResolveResult, resume: Path | None,
                      cover_letter: Path | None, cached: dict[str, str]) -> None:
        if canon == "resume" or (canon is None and f.required and resume and "cover" not in f.label.lower()):
            if resume:
                res.answers[f.ref] = Answer(str(resume), AnswerSource.FILE)
            elif f.required:
                res.pending.append(PendingQuestion(f, QuestionCategory.PERSONAL, "no resume file found in resumes/"))
            return
        if canon == "cover_letter":
            if cover_letter:
                res.answers[f.ref] = Answer(str(cover_letter), AnswerSource.FILE)
            elif f.required:
                # handler generates the file via Codex and calls resolve again with cover_letter set
                res.pending.append(PendingQuestion(f, QuestionCategory.COMPLEX, "cover letter required"))
            else:
                res.skipped.append(f)
            return
        if f.required:
            res.pending.append(PendingQuestion(f, QuestionCategory.PERSONAL, f"file upload needed: {f.label}"))
        else:
            res.skipped.append(f)

    # ------------------------------------------------------------------
    def _question_in(self, f: FormField) -> QuestionIn:
        return QuestionIn(id=f.ref, label=f.label[:300], kind=str(f.kind), options=fr.real_options(f.options)[:40],
                          required=f.required, max_length=f.max_length)

    def _profile_facts(self) -> dict[str, Any]:
        """Facts the LOCAL model may use. Contact details are excluded: they are only filled by rules."""
        p = self.profile
        edu = p.primary_education
        return {
            "school": edu.school, "degree": edu.degree, "major": edu.major, "graduation": edu.graduation_date,
            "gpa": edu.gpa, "city": p.personal.location.city, "state": p.personal.location.state,
            "country": p.personal.location.country, "skills": p.skills[:30],
            "earliest_start": p.preferences.earliest_start_date, "willing_to_relocate": p.preferences.willing_to_relocate,
            "work_models": p.preferences.work_models, "how_did_you_hear": p.preferences.how_did_you_hear,
        }

    async def _resolve_with_models(self, items: list[tuple[FormField, str | None]], job: Job, res: ResolveResult) -> None:
        jc = self.job_context(job)
        by_ref = {f.ref: f for f, _ in items}
        categories: dict[str, str] = {}

        # 5. local model (classification + routine answers)
        if self.local is not None and self.local.available():
            try:
                out = await self.local.classify_questions([self._question_in(f) for f, _ in items],
                                                          self._profile_facts(), jc, job_id=job.id)
            except Exception as e:  # model failure must never kill the workflow
                log.warning("local model failed: %s", e)
                out = []
            for c in out:
                ref = c.get("id")
                if ref not in by_ref:
                    continue  # model invented an id
                f = by_ref[ref]
                cat = c.get("category", "unknown")
                categories[ref] = cat
                if cat == "routine" and c.get("answer") and float(c.get("confidence", 0)) >= 0.7:
                    v = self._validate_local_answer(f, str(c["answer"]))
                    if v is not None:
                        res.answers[ref] = Answer(v, AnswerSource.LOCAL_LLM, float(c.get("confidence", 0.7)))

        remaining = [(f, canon) for f, canon in items if f.ref not in res.answers]
        complex_qs: list[FormField] = []
        for f, canon in remaining:
            cat = categories.get(f.ref)
            if cat is None:  # no local model: deterministic fallback
                cat = "complex" if (f.kind == FieldKind.TEXTAREA or (f.max_length or 0) >= LONG_TEXT_MIN) else "personal"
            if cat == "skip" and not f.required:
                res.skipped.append(f)
            elif cat == "complex" and f.kind in (FieldKind.TEXTAREA, FieldKind.TEXT):
                # optional essays are left blank: saves Codex calls and avoids filler text
                (complex_qs if f.required else res.skipped).append(f)
            elif cat == "legal":
                res.pending.append(PendingQuestion(f, QuestionCategory.LEGAL, "legal certification"))
            elif not f.required:
                res.skipped.append(f)
            else:
                res.pending.append(PendingQuestion(f, QuestionCategory.PERSONAL if cat == "personal" else QuestionCategory.UNKNOWN,
                                                   "not covered by your profile or answer bank"))

        # 6. Codex, one batch per page
        if complex_qs:
            await self._codex_batch(complex_qs, job, jc, res)

    def _validate_local_answer(self, f: FormField, answer: str) -> str | bool | None:
        if f.is_choice:
            return fr.match_option(answer, f.options, threshold=0.9)
        if f.kind == FieldKind.CHECKBOX:
            return None  # checkboxes are consent-like; never model-decided
        problems = validate_generated_text(answer, max_len=min(f.max_length or 300, 300),
                                           allowed_urls=self._allowed_urls(), allowed_emails=self._allowed_emails(),
                                           secret_values=all_secret_values())
        return None if problems else answer

    def _allowed_urls(self) -> list[str]:
        p = self.profile.personal
        return [u for u in (p.linkedin, p.github, p.portfolio, p.website) if u]

    def _allowed_emails(self) -> list[str]:
        return [e for e in (self.profile.personal.email,) if e]

    def codex_cache_key(self, f: FormField, job: Job) -> str:
        raw = f"{question_key(f)}|{options_signature(f.options)}|{job.company}|{job.role_type}"
        return "codex:q:" + hashlib.sha256(raw.encode()).hexdigest()

    async def _codex_batch(self, qs: list[FormField], job: Job, jc: JobContext, res: ResolveResult) -> None:
        todo: list[FormField] = []
        for f in qs:
            hit = self.db.cache_get(self.codex_cache_key(f, job), max_age_s=30 * 86400)
            if hit:
                res.answers[f.ref] = Answer(hit, AnswerSource.CODEX, note="cached")
            else:
                todo.append(f)
        if not todo:
            return
        if self.codex is None or not self.codex.available():
            for f in todo:
                res.pending.append(PendingQuestion(f, QuestionCategory.COMPLEX, "written answer needed (Codex unavailable)"))
            return
        try:
            out = await self.codex.answer_questions([self._question_in(f) for f in todo], jc,
                                                    self.profile.codex_safe_context(job.role_type or "swe"), job_id=job.id)
        except Exception as e:
            log.warning("codex failed: %s", e)
            out = {}
        for f in todo:
            text = out.get(f.ref)
            problems = validate_generated_text(text or "", max_len=f.max_length or 4000, allowed_urls=self._allowed_urls(),
                                               allowed_emails=[], secret_values=all_secret_values() + self.profile.sensitive_values())
            if text and not problems:
                res.answers[f.ref] = Answer(text, AnswerSource.CODEX)
                self.db.cache_set(self.codex_cache_key(f, job), text)
            else:
                res.pending.append(PendingQuestion(f, QuestionCategory.COMPLEX, "written answer needed" + (f" ({problems[0]})" if text else ""),
                                                   suggestion=text if text and problems == ["too long"] else None))

    # ------------------------------------------------------------------
    def record_pending(self, job: Job, pending: list[PendingQuestion]) -> int:
        """Store questions for you. Returns how many are new."""
        new = 0
        for q in pending:
            qid = self.db.add_question(job.id, question_key(q.field), q.field.label or q.field.name, str(q.field.kind),
                                       fr.real_options(q.field.options), str(q.category), q.reason, q.suggestion)
            new += qid is not None
        return new

    def save_user_answer(self, qid: int, answer: str, scope: str) -> None:
        """scope: 'once' (this application) or 'always' (answer bank). Legal certifications are never saved permanently."""
        q = self.db.get_question(qid)
        if q is None:
            raise KeyError(qid)
        if q["category"] == str(QuestionCategory.LEGAL):
            scope = "once"
        self.db.answer_question(qid, answer, "global" if scope == "always" else "job")
        if scope == "always":
            self.bank.save(q["label"], answer, json.loads(q["options"] or "[]"), source="user")
