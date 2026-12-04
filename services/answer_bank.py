"""Permanent answer bank stored in data/answer_bank.json (human-editable).

Answers saved "for this application only" live in the database (questions table) instead.
Lookup is deterministic: exact normalized match first, then a strict fuzzy match.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

STOPWORDS = {"the", "a", "an", "please", "your", "you", "do", "are", "is", "of", "to", "in", "for", "this", "at",
             "with", "on", "and", "or", "if", "any", "we", "us", "our", "will", "be", "have"}


def normalize_question(label: str) -> str:
    s = label.lower()
    s = re.sub(r"\(required\)|\brequired\b|\*|\(optional\)|\boptional\b", " ", s)
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", "", s)  # on-site == onsite
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:300]


def options_signature(options: list[str]) -> str:
    return "|".join(sorted(normalize_question(o) for o in options if o.strip()))[:500]


def _content_tokens(norm: str) -> set[str]:
    return {t for t in norm.split() if t not in STOPWORDS}


@dataclass
class BankEntry:
    question: str
    norm: str
    answer: str
    options_sig: str = ""
    source: str = "user"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    uses: int = 0


class AnswerBank:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.entries: list[BankEntry] = []
        self._mtime = 0.0
        self.reload()

    def reload(self) -> None:
        if not self.path.exists():
            self.entries = []
            return
        mtime = self.path.stat().st_mtime
        if mtime == self._mtime:
            return
        data = json.loads(self.path.read_text() or "{}")
        entries = []
        for e in data.get("answers", []):
            if not e.get("question") or "answer" not in e:
                continue
            e.setdefault("norm", normalize_question(e["question"]))
            entries.append(BankEntry(**{k: v for k, v in e.items() if k in BankEntry.__dataclass_fields__}))
        self.entries = entries
        self._mtime = mtime

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "answers": [asdict(e) for e in self.entries]}
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".answer_bank.")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        self._mtime = self.path.stat().st_mtime

    def save(self, question: str, answer: str, options: list[str] | None = None, source: str = "user") -> None:
        norm, sig = normalize_question(question), options_signature(options or [])
        with self._lock:
            self.reload()
            for e in self.entries:
                if e.norm == norm and e.options_sig == sig:
                    e.answer, e.source = answer, source
                    break
            else:
                self.entries.append(BankEntry(question=question, norm=norm, answer=answer, options_sig=sig, source=source))
            self._write()

    def delete(self, index: int) -> bool:
        with self._lock:
            self.reload()
            if 0 <= index < len(self.entries):
                self.entries.pop(index)
                self._write()
                return True
            return False

    def lookup(self, question: str, options: list[str] | None = None) -> BankEntry | None:
        """Exact match, or a near-identical question whose answer is valid for these options."""
        self.reload()
        norm, sig = normalize_question(question), options_signature(options or [])
        opts_norm = {normalize_question(o) for o in (options or [])}
        best: tuple[float, BankEntry] | None = None
        for e in self.entries:
            if e.norm == norm and (not sig or e.options_sig in ("", sig) or normalize_question(e.answer) in opts_norm):
                return e
            ratio = SequenceMatcher(None, e.norm, norm).ratio()
            a, b = _content_tokens(e.norm), _content_tokens(norm)
            jacc = len(a & b) / max(len(a | b), 1)
            if ratio >= 0.9 and jacc >= 0.8:
                if options and normalize_question(e.answer) not in opts_norm:
                    continue  # saved answer would not fit this dropdown
                if best is None or ratio > best[0]:
                    best = (ratio, e)
        return best[1] if best else None

    def mark_used(self, entry: BankEntry) -> None:
        with self._lock:
            entry.uses += 1
            try:
                self._write()
            except OSError:
                pass
