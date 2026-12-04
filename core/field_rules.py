"""Deterministic form understanding: label -> canonical key -> profile value -> option.

This layer runs before any model. It never invents values: a canonical key whose
profile value is empty resolves to None, which sends the question to you.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from core.models import FieldKind, FormField
from core.profile import Profile

# Order matters: the first match wins.
RULES: list[tuple[str, str]] = [
    # legal/consent before anything that might mention names etc.
    ("work_auth", r"(legally )?(authori[sz]ed|eligible|permitted|right) to work|work authori[sz]ation|employment eligibility"),
    ("sponsorship", r"sponsor(ship)?|h-?1b|visa status|require (a )?visa|immigration (support|status)"),
    ("over_18", r"(at least|over|older than) (the age of )?18|18 years( of age)?( or older)?|\bage of majority\b"),
    ("legal_cert", r"\b(i )?(hereby )?(certify|attest|acknowledge|affirm|agree to|consent to|e-?signature|electronic signature|sign(ature)? here|background check|drug (test|screen)|terms (and|&) conditions|privacy (policy|notice)|accurate and complete)\b"),
    ("previously_employed", r"(previously|ever|currently|formerly) (been )?(employed|worked|work) (by|for|at)|former employee|worked (here|for us) before"),
    ("relative_employed", r"relatives?|family members? (who )?(work|employed)"),
    ("non_compete", r"non-?compete|non-?solicit"),
    ("referral", r"\breferr(ed|al)\b|employee referral|who referred"),
    ("how_heard", r"how did you (hear|find|learn)|where did you (hear|find|learn)|source of (application|referral)|how did you come across"),
    ("preferred_name", r"preferred (first )?name|nickname|name you go by"),
    ("first_name", r"\b(legal )?first name|given name|^first$"),
    ("last_name", r"\b(legal )?last name|family name|surname|^last$"),
    ("full_name", r"^(full |legal |your )?name$|full (legal )?name|^name \*?$"),
    ("pronouns", r"pronouns?"),
    ("email", r"e-?mail"),
    ("phone_country_code", r"(phone|country) (country )?code|dialing code"),
    ("phone", r"phone|mobile|cell|telephone"),
    ("linkedin", r"linkedin"),
    ("github", r"github"),
    ("portfolio", r"portfolio|personal (website|site)|^website$|website url|other website|blog"),
    ("address", r"street|address line|^address|mailing address"),
    ("postal_code", r"zip|postal"),
    ("city", r"^city$|city of residence|current city"),
    ("state", r"^state|province|region"),
    ("country", r"^country|country of residence"),
    ("location", r"current location|where are you (currently )?(located|based)|^location$|city,? state"),
    ("school", r"school|university|college|institution"),
    ("degree", r"degree( type)?$|level of education|highest (level of )?education|degree (pursuing|program)"),
    ("major", r"major|field of study|discipline|area of study|concentration"),
    ("minor", r"\bminor\b"),
    ("gpa", r"\bgpa\b|grade point"),
    ("graduation_date", r"graduat(ion|e) (date|month)|expected graduation|when (do|will) you graduate|end date.*(education|school)"),
    ("graduation_year", r"graduation year|class of|year of graduation"),
    ("earliest_start", r"(earliest|available|availability).*(start|begin)|start date|when can you start"),
    ("relocate", r"relocat"),
    ("salary", r"salary|compensation|pay expectation|hourly rate|desired pay"),
    ("current_company", r"current (company|employer)|^company$|most recent (company|employer)"),
    ("gender", r"\bgender\b|\bsex\b"),
    ("hispanic", r"hispanic|latin[oax]"),
    ("race", r"\brace\b|ethnicit"),
    ("veteran", r"veteran|military|armed forces"),
    ("disability", r"disabilit"),
    ("sexual_orientation", r"sexual orientation"),
    ("transgender", r"transgender"),
    ("citizenship", r"citizenship|citizen of"),
    ("resume", r"resume|cv\b|curriculum vitae"),
    ("cover_letter", r"cover letter|motivation letter"),
    ("transcript", r"transcript"),
]
_COMPILED = [(k, re.compile(p, re.I)) for k, p in RULES]

# Questions whose answers depend on facts that only you can provide or that are legally sensitive.
NEVER_LLM_KEYS = {"work_auth", "sponsorship", "over_18", "legal_cert", "citizenship", "previously_employed",
                  "relative_employed", "non_compete", "salary", "gender", "race", "hispanic", "veteran", "disability",
                  "sexual_orientation", "transgender"}
EEO_KEYS = {"gender", "race", "hispanic", "veteran", "disability", "sexual_orientation", "transgender"}

YES = re.compile(r"^(yes|y|true|i am|i do|i will|i have|i can|i would|i'm|authorized|agree|i agree|i accept|accept|i certify|i acknowledge)\b", re.I)
NO = re.compile(r"^(no|n|false|i am not|i do not|i don't|i will not|i won't|i have not|i haven't|i cannot|not)\b", re.I)
DECLINE = re.compile(r"decline|prefer not|don.?t wish|do not wish|not (wish )?to (answer|disclose|self.?identify)|choose not|rather not|do not want to answer|not specified|i don.?t want", re.I)
PLACEHOLDER_OPTION = re.compile(r"^(select|choose|please select|--+|—|-|none selected|pick one|select\.\.\.|select one|please choose)(\b.*)?$", re.I)

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto Rico",
}
COUNTRY_ALIASES = {"united states": ["united states", "united states of america", "usa", "us", "u s", "u s a", "america"]}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def classify_label(f: FormField) -> str | None:
    """Canonical key for a field, from its label, then its name attribute."""
    label = re.sub(r"\s*\*\s*$", "", f.label or "").strip()
    if f.kind == FieldKind.FILE:
        for key in ("resume", "cover_letter", "transcript"):
            if re.search(dict(RULES)[key], f"{label} {f.name}", re.I):
                return key
        return None
    for key, pat in _COMPILED:
        if pat.search(label):
            return key
    name = re.sub(r"[_\-\[\]\.]+", " ", f.name or "")
    if name.strip():
        for key, pat in _COMPILED:
            if key not in ("legal_cert",) and pat.search(name):
                return key
    return None


def real_options(options: list[str]) -> list[str]:
    return [o for o in options if o and o.strip() and not PLACEHOLDER_OPTION.match(o.strip())]


def _bool_option(value: bool, options: list[str]) -> str | None:
    pat = YES if value else NO
    hits = [o for o in options if pat.search(o.strip())]
    if len(hits) == 1:
        return hits[0]
    if hits:  # prefer the shortest ("Yes" over "Yes, but...")
        return sorted(hits, key=len)[0]
    return None


def match_option(value: str | bool, options: list[str], *, threshold: float = 0.82) -> str | None:
    """Map a desired value onto one of the available options, or None if not confident."""
    opts = real_options(options)
    if not opts:
        return None
    if isinstance(value, bool):
        return _bool_option(value, opts)
    v = norm(str(value))
    if not v:
        return None
    if v in ("yes", "true"):
        return _bool_option(True, opts)
    if v in ("no", "false"):
        return _bool_option(False, opts)
    by_norm = {norm(o): o for o in opts}
    if v in by_norm:
        return by_norm[v]
    if DECLINE.search(v):
        hits = [o for o in opts if DECLINE.search(o)]
        return sorted(hits, key=len)[0] if hits else None
    # state abbreviation <-> name
    up = str(value).strip().upper()
    if up in US_STATES and norm(US_STATES[up]) in by_norm:
        return by_norm[norm(US_STATES[up])]
    for abbr, name in US_STATES.items():
        if v == norm(name) and abbr.lower() in by_norm:
            return by_norm[abbr.lower()]
    for canon, aliases in COUNTRY_ALIASES.items():
        if v in aliases:
            for a in aliases:
                if a in by_norm:
                    return by_norm[a]
    # option contains the value as a whole phrase (e.g. "Bachelor's" in "Bachelor's Degree")
    contains = [o for o in opts if re.search(rf"\b{re.escape(v)}\b", norm(o))]
    if len(contains) == 1:
        return contains[0]
    scored = sorted(((SequenceMatcher(None, v, norm(o)).ratio(), o) for o in opts), reverse=True)
    if scored and scored[0][0] >= threshold and (len(scored) == 1 or scored[0][0] - scored[1][0] > 0.05):
        return scored[0][1]
    return None


def _fmt_month(ym: str | None, hint: str) -> str | None:
    """Format a YYYY-MM date to what the field hint suggests (MM/YYYY default)."""
    if not ym:
        return None
    m = re.match(r"(\d{4})-(\d{2})", ym)
    if not m:
        return ym
    y, mo = m.groups()
    h = hint.lower()
    if "yyyy-mm" in h:
        return f"{y}-{mo}"
    if "mm/dd/yyyy" in h:
        return f"{mo}/01/{y}"
    return f"{mo}/{y}"


def _bool_text(v: bool | None) -> str | None:
    return None if v is None else ("Yes" if v else "No")


@dataclass
class ProfileValue:
    value: str | bool | None
    is_bool: bool = False


def profile_value(key: str, f: FormField, profile: Profile, *, company: str | None = None) -> ProfileValue:
    """Look up a canonical key in the profile. value=None means unknown (ask the human)."""
    p, edu, wa, eeo, pref = profile.personal, profile.primary_education, profile.work_authorization, profile.eeo, profile.preferences
    loc = p.location
    hint = f"{f.hint} {f.label}"
    simple: dict[str, str | None] = {
        "first_name": p.first_name,
        "last_name": p.last_name,
        "full_name": p.full_name,
        "preferred_name": p.preferred_name or p.first_name,
        "pronouns": p.pronouns,
        "email": p.email,
        "phone": p.phone,
        "phone_country_code": p.phone_country_code,
        "linkedin": p.linkedin,
        "github": p.github,
        "portfolio": p.portfolio or p.website or p.github,
        "address": loc.street_address,
        "postal_code": loc.postal_code,
        "city": loc.city,
        "state": loc.state,
        "country": loc.country,
        "location": ", ".join(x for x in (loc.city, loc.state) if x) or None,
        "school": edu.school,
        "degree": edu.degree,
        "major": edu.major,
        "minor": edu.minor,
        "gpa": edu.gpa,
        "graduation_date": _fmt_month(edu.graduation_date, hint),
        "graduation_year": edu.graduation_year,
        "earliest_start": pref.earliest_start_date,
        "salary": pref.desired_salary,
        "current_company": profile.current_company or edu.school,
        "how_heard": pref.how_did_you_hear,
        "citizenship": wa.citizenship_status,
        "gender": eeo.gender,
        "race": eeo.race,
        "hispanic": eeo.hispanic_latino,
        "veteran": eeo.veteran,
        "disability": eeo.disability,
        "sexual_orientation": eeo.sexual_orientation,
        "transgender": eeo.transgender,
    }
    if key in simple:
        return ProfileValue(simple[key])
    if key == "work_auth":
        return ProfileValue(wa.authorized_to_work_us, is_bool=True)
    if key == "over_18":
        return ProfileValue(wa.over_18, is_bool=True)
    if key == "relocate":
        return ProfileValue(pref.willing_to_relocate, is_bool=True)
    if key == "sponsorship":
        label = f.label.lower()
        now, fut = wa.requires_sponsorship_now, wa.requires_sponsorship_future
        if "future" in label and "now" not in label:
            return ProfileValue(fut, is_bool=True)
        if now is None or fut is None:
            # "now or in the future" needs both answers unless one is already True
            return ProfileValue(True if (now or fut) else None, is_bool=True)
        return ProfileValue(now or fut, is_bool=True)
    if key == "previously_employed":
        if company is None:
            return ProfileValue(None)
        prev = {norm(c) for c in pref.previously_employed_by}
        return ProfileValue(norm(company) in prev, is_bool=True)
    return ProfileValue(None)


def render_value(pv: ProfileValue, f: FormField) -> str | bool | None:
    """Turn a profile value into what the field needs (an option label, text, or a checkbox state)."""
    if pv.value is None:
        return None
    if f.kind == FieldKind.CHECKBOX:
        return bool(pv.value) if pv.is_bool else None
    if f.kind == FieldKind.COMBOBOX and not real_options(f.options):
        # typeahead whose options appear only after typing: type the text value
        return None if pv.is_bool else str(pv.value)
    if f.is_choice:
        return match_option(pv.value, f.options)
    if pv.is_bool:
        return _bool_text(pv.value)  # type: ignore[arg-type]
    return str(pv.value)
