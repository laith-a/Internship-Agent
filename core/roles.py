"""Deterministic role targeting: is this an internship we want, and which resume fits?"""

from __future__ import annotations

import re
from dataclasses import dataclass

INTERN = re.compile(r"\b(intern|internship|co-?op|summer (analyst|associate|engineer)|apprentice(ship)?)\b", re.I)
SWE = re.compile(
    r"\b(software|swe|sde|developer|engineer(ing)?|backend|back-end|frontend|front-end|full[- ]?stack|mobile|ios|android|"
    r"machine learning|ml|ai|data engineer|infrastructure|platform|devops|site reliability|sre|security engineer|"
    r"embedded|firmware|systems|cloud|web|quant(itative)? developer|research engineer|computer science)\b",
    re.I,
)
PM = re.compile(
    r"\b(product manag(er|ement)|apm|associate product|product owner|product intern|technical program|tpm|"
    r"program manag(er|ement)|product strategy|product operations|product analyst|product design(er)?)\b",
    re.I,
)
# Engineering-sounding titles that are not software roles.
NON_SOFTWARE_ENGINEERING = re.compile(
    r"\b(mechanical|civil|chemical|electrical|manufacturing|process|structural|hardware test|industrial|aerospace|"
    r"biomedical|environmental|nuclear|field service|sales engineer|construction|quality engineer|facilities)\b",
    re.I,
)


@dataclass
class RoleDecision:
    relevant: bool
    role_type: str | None  # "swe" | "pm" | None
    reason: str
    confident: bool = True  # False -> the local model may take a second look


def classify_role(title: str | None, description: str | None = None, *, wanted: list[str] | None = None,
                  exclude_keywords: list[str] | None = None) -> RoleDecision:
    wanted = wanted or ["swe", "pm"]
    t = (title or "").strip()
    if not t:
        return RoleDecision(False, None, "no title", confident=False)
    low = t.lower()
    for kw in exclude_keywords or []:
        if re.search(rf"\b{re.escape(kw.lower())}\b", low):
            return RoleDecision(False, None, f"excluded keyword '{kw}'")
    if not INTERN.search(t):
        return RoleDecision(False, None, "not an internship")
    if PM.search(t) and "pm" in wanted:
        return RoleDecision(True, "pm", "product/program management title")
    if SWE.search(t) and not NON_SOFTWARE_ENGINEERING.search(t) and "swe" in wanted:
        return RoleDecision(True, "swe", "software engineering title")
    if NON_SOFTWARE_ENGINEERING.search(t) and not re.search(r"\bsoftware\b", t, re.I):
        return RoleDecision(False, None, "non-software engineering role")
    # Title is ambiguous (e.g. "Summer Intern 2027", "Technology Intern"): look at the description.
    d = description or ""
    pm_hits, swe_hits = len(PM.findall(d)), len(SWE.findall(d))
    if pm_hits or swe_hits:
        role = "pm" if pm_hits > swe_hits else "swe"
        if role in wanted:
            return RoleDecision(True, role, "inferred from description", confident=False)
    if re.search(r"\b(technology|tech|it|data|analytics|computer|digital)\b", low):
        return RoleDecision("swe" in wanted, "swe" if "swe" in wanted else None, "generic technology internship", confident=False)
    return RoleDecision(False, None, "not a target role", confident=False)
