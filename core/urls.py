"""URL canonicalization, ATS detection and duplicate keys (all deterministic)."""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = re.compile(
    r"^(utm_.*|gclid|fbclid|mc_[a-z]+|ref|referrer|source|src|lever-source.*|lever-origin|gh_src|trk|trackingid|"
    r"ccuid|jobpipeline|iis|iisn|mobile|needsredirect|_ga|campaign|sc_.*|hsa_.*|codes)$",
    re.I,
)

ATS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("greenhouse", re.compile(r"(^|\.)greenhouse\.io$")),
    ("lever", re.compile(r"(^|\.)lever\.co$")),
    ("ashby", re.compile(r"(^|\.)ashbyhq\.com$")),
    ("workday", re.compile(r"(^|\.)(myworkdayjobs|myworkdaysite|workday)\.com$")),
    ("icims", re.compile(r"(^|\.)icims\.com$")),
    ("smartrecruiters", re.compile(r"(^|\.)smartrecruiters\.com$")),
    ("jobright", re.compile(r"(^|\.)jobright\.ai$")),
]

ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "greenhouse": re.compile(r"/jobs/(\d+)"),
    "lever": re.compile(r"lever\.co/[^/]+/([0-9a-f-]{36})"),
    "ashby": re.compile(r"ashbyhq\.com/[^/]+/([0-9a-f-]{36})"),
    "workday": re.compile(r"_((?:JR|R|REQ|R-)?[-_]?\d{3,}[-\w]*)(?:/|\?|$)", re.I),
    "icims": re.compile(r"/jobs/(\d+)"),
    "smartrecruiters": re.compile(r"smartrecruiters\.com/[^/]+/(\d+)"),
    "jobright": re.compile(r"/jobs/info/([0-9a-f]{24})"),
}


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def detect_ats(url: str) -> str | None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    for name, pat in ATS_PATTERNS:
        if pat.search(host):
            return name
    # Greenhouse embedded on a company careers page
    if "gh_jid=" in (parts.query or ""):
        return "greenhouse"
    return None


def canonicalize(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    ats = detect_ats(url)
    # Form sub-pages point at the same posting.
    if ats == "lever":
        path = re.sub(r"/apply/?$", "", path)
    elif ats == "ashby":
        path = re.sub(r"/application/?$", "", path)
    elif ats == "smartrecruiters":
        path = re.sub(r"/apply/?$", "", path)
    elif ats == "workday":
        path = re.sub(r"/(apply|apply/applyManually|apply/autofillWithResume)/?$", "", path, flags=re.I)
        path = re.sub(r"^/[a-z]{2}-[A-Z]{2}/", "/", path)  # locale prefix
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if not TRACKING_PARAMS.match(k)]
    query.sort()
    return urlunsplit(("https", host + port, path, urlencode(query), ""))


def external_id(url: str) -> str | None:
    ats = detect_ats(url)
    if not ats:
        return None
    if ats == "greenhouse":
        q = dict(parse_qsl(urlsplit(url).query))
        if q.get("gh_jid"):
            return f"greenhouse:{q['gh_jid']}"
        if q.get("token"):
            return f"greenhouse:{q['token']}"
    m = ID_PATTERNS[ats].search(url)
    return f"{ats}:{m.group(1).lower()}" if m else None


def normalize_text(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"\b(inc|llc|ltd|corp|corporation|co|company|technologies|technology)\b\.?", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_title(title: str | None) -> str:
    t = normalize_text(title)
    t = re.sub(r"\b(summer|fall|winter|spring)?\s*20\d\d\b", " ", t)
    t = re.sub(r"\b(intern(ship)?s?)\b", "intern", t)
    t = re.sub(r"\b(req|job|id|r)\s*\d+\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def dedupe_key(company: str | None, title: str | None) -> str | None:
    c, t = normalize_text(company), normalize_title(title)
    if not c or not t:
        return None
    return f"{c}|{t}"


def is_http_url(url: str) -> bool:
    try:
        p = urlsplit(url)
    except ValueError:
        return False
    return p.scheme in ("http", "https") and bool(p.hostname)
