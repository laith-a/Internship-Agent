"""Company watcher: poll public ATS job-board APIs and report new internship postings.

Supported boards (public, unauthenticated JSON):
  greenhouse       https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true
  lever            https://api.lever.co/v0/postings/{board}?mode=json
  ashby            https://api.ashbyhq.com/posting-api/job-board/{board}
  smartrecruiters  https://api.smartrecruiters.com/v1/companies/{board}/postings

A seen-set per board is kept in the kv table (``watcher:seen:<ats>:<board>``) so each posting is
only evaluated once. Posting text is untrusted: it is stripped to plain text, truncated, and only
ever used for deterministic classification or the local model's relevant/role_type decision.
"""

from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from core.config import Settings, WatchedCompany
from core.interfaces import LocalModel
from core.models import JobStatus
from core.roles import RoleDecision, classify_role
from core.urls import canonicalize, dedupe_key, detect_ats, external_id, is_http_url
from services.access import RateLimiter, RobotsPolicy
from services.database import Database, Job
from services.jobright import location_ok

log = logging.getLogger(__name__)

API_URLS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true",
    "lever": "https://api.lever.co/v0/postings/{board}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{board}",
    "smartrecruiters": "https://api.smartrecruiters.com/v1/companies/{board}/postings",
}
SEEN_KEY = "watcher:seen:{ats}:{board}"
MAX_SEEN = 5000
MAX_DESCRIPTION = 4000
LLM_DESCRIPTION = 1500

# Suggestions for the setup wizard only. UNVERIFIED: board tokens change and companies switch ATS;
# the wizard must validate each one (fetch once) before saving it to config.yaml.
SUGGESTED_COMPANIES: list[dict[str, str]] = [
    {"name": "Stripe", "ats": "greenhouse", "board": "stripe"},
    {"name": "Airbnb", "ats": "greenhouse", "board": "airbnb"},
    {"name": "Databricks", "ats": "greenhouse", "board": "databricks"},
    {"name": "Robinhood", "ats": "greenhouse", "board": "robinhood"},
    {"name": "Figma", "ats": "greenhouse", "board": "figma"},
    {"name": "Discord", "ats": "greenhouse", "board": "discord"},
    {"name": "Cloudflare", "ats": "greenhouse", "board": "cloudflare"},
    {"name": "Coinbase", "ats": "greenhouse", "board": "coinbase"},
    {"name": "Palantir", "ats": "lever", "board": "palantir"},
    {"name": "Plaid", "ats": "lever", "board": "plaid"},
    {"name": "Ramp", "ats": "ashby", "board": "ramp"},
    {"name": "Notion", "ats": "ashby", "board": "notion"},
    {"name": "Linear", "ats": "ashby", "board": "linear"},
    {"name": "OpenAI", "ats": "ashby", "board": "openai"},
    {"name": "Visa", "ats": "smartrecruiters", "board": "Visa"},
]
SUGGESTIONS_ARE_UNVERIFIED = True

_TAG = re.compile(r"<[^>]+>")
_BLOCK = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr)\b[^>]*>", re.I)
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)


def html_to_text(s: str | None, max_chars: int = MAX_DESCRIPTION) -> str:
    if not s:
        return ""
    t = html.unescape(s)  # Greenhouse content is HTML-escaped HTML
    t = _SCRIPT.sub(" ", t)
    t = _BLOCK.sub("\n", t)
    t = _TAG.sub("", t)
    t = html.unescape(t)
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return t[:max_chars]


@dataclass
class Posting:
    id: str
    title: str
    url: str
    apply_url: str | None = None
    location: str = ""
    description: str = ""
    posted_at: str | None = None


def announce(job: Job) -> str:
    """Notification text for a newly discovered posting."""
    return f"🆕 {job.company} posted {job.title}" + (f" ({job.location})" if job.location else "")


# ----------------------------------------------------------------------------- per-ATS parsers
def _s(v: Any) -> str:
    return "" if v is None else str(v).strip()


def parse_greenhouse(data: Any, board: str) -> list[Posting]:
    out = []
    for j in (data or {}).get("jobs") or []:
        url = _s(j.get("absolute_url"))
        if not j.get("id") or not url:
            continue
        out.append(Posting(id=_s(j["id"]), title=_s(j.get("title")), url=url,
                           location=_s((j.get("location") or {}).get("name")),
                           description=html_to_text(j.get("content")), posted_at=_s(j.get("updated_at")) or None))
    return out


def parse_lever(data: Any, board: str) -> list[Posting]:
    out = []
    for j in data if isinstance(data, list) else []:
        url = _s(j.get("hostedUrl"))
        if not j.get("id") or not url:
            continue
        created = j.get("createdAt")
        out.append(Posting(id=_s(j["id"]), title=_s(j.get("text")), url=url, apply_url=_s(j.get("applyUrl")) or None,
                           location=_s((j.get("categories") or {}).get("location")),
                           description=html_to_text(j.get("descriptionPlain") or j.get("description")),
                           posted_at=_s(created) or None))
    return out


def parse_ashby(data: Any, board: str) -> list[Posting]:
    out = []
    for j in (data or {}).get("jobs") or []:
        url = _s(j.get("jobUrl"))
        if not j.get("id") or not url or j.get("isListed") is False:
            continue
        loc = j.get("location")
        if isinstance(loc, dict):
            loc = loc.get("name") or loc.get("locationName")
        out.append(Posting(id=_s(j["id"]), title=_s(j.get("title")), url=url, apply_url=_s(j.get("applyUrl")) or None,
                           location=_s(loc), description=html_to_text(j.get("descriptionPlain") or j.get("descriptionHtml")),
                           posted_at=_s(j.get("publishedAt")) or None))
    return out


def parse_smartrecruiters(data: Any, board: str) -> list[Posting]:
    out = []
    for j in (data or {}).get("content") or []:
        pid = _s(j.get("id"))
        if not pid:
            continue
        loc = j.get("location") or {}
        location = ", ".join(x for x in (_s(loc.get("city")), _s(loc.get("region")), _s(loc.get("country"))) if x)
        if loc.get("remote"):
            location = (location + " (Remote)").strip()
        out.append(Posting(id=pid, title=_s(j.get("name")), url=f"https://jobs.smartrecruiters.com/{board}/{pid}",
                           location=location, posted_at=_s(j.get("releasedDate")) or None))
    return out


PARSERS = {"greenhouse": parse_greenhouse, "lever": parse_lever, "ashby": parse_ashby,
           "smartrecruiters": parse_smartrecruiters}


# ----------------------------------------------------------------------------- watcher
class CompanyWatcher:
    def __init__(self, settings: Settings, db: Database, local_model: LocalModel | None = None, *,
                 client: httpx.AsyncClient | None = None, limiter: RateLimiter | None = None,
                 robots: RobotsPolicy | Any | None = None):
        self.settings = settings
        self.db = db
        self.local = local_model
        self._client = client
        self.limiter = limiter or RateLimiter(settings.rate_limits)
        self.robots = robots or RobotsPolicy(settings.rate_limits)

    # ----- seen-set ----------------------------------------------------------
    def _seen(self, ats: str, board: str) -> list[str]:
        raw = self.db.kv_get(SEEN_KEY.format(ats=ats, board=board.lower()))
        try:
            return list(json.loads(raw)) if raw else []
        except ValueError:
            return []

    def _save_seen(self, ats: str, board: str, ids: list[str]) -> None:
        self.db.kv_set(SEEN_KEY.format(ats=ats, board=board.lower()), json.dumps(ids[-MAX_SEEN:]))

    # ----- fetching ----------------------------------------------------------------
    async def fetch(self, client: httpx.AsyncClient, company: WatchedCompany) -> list[Posting]:
        url = API_URLS[company.ats].format(board=company.board)
        if not await self.robots.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        await self.limiter.wait(url)
        r = await client.get(url, headers={"Accept": "application/json"})
        if r.status_code == 429:
            self.limiter.penalize(url, 300)
        r.raise_for_status()
        return PARSERS[company.ats](r.json(), company.board)

    # ----- classification ----------------------------------------------------------
    async def classify(self, posting: Posting) -> RoleDecision:
        t = self.settings.targeting
        d = classify_role(posting.title, posting.description, wanted=list(t.role_types),
                          exclude_keywords=t.exclude_title_keywords)
        if d.confident:
            return d
        if not (self.settings.sources.watcher.use_local_llm and self.local is not None):
            return d
        try:
            if not self.local.available():
                return d
            res = await self.local.classify_role(posting.title, posting.description[:LLM_DESCRIPTION])
        except Exception as e:  # noqa: BLE001
            log.warning("watcher: local model failed: %s", type(e).__name__)
            return d
        if not isinstance(res, dict) or not isinstance(res.get("relevant"), bool):
            return d
        role = res.get("role_type")
        if res["relevant"] and role in t.role_types:
            return RoleDecision(True, role, "local model", confident=False)
        if res["relevant"] is False:
            return RoleDecision(False, None, "local model: not relevant", confident=False)
        return d

    # ----- polling ----------------------------------------------------------------
    async def poll_company(self, client: httpx.AsyncClient, company: WatchedCompany) -> list[Job]:
        postings = await self.fetch(client, company)
        seen = self._seen(company.ats, company.board)
        seen_set = set(seen)
        new_jobs: list[Job] = []
        for p in postings:
            if p.id in seen_set:
                continue
            seen.append(p.id)
            seen_set.add(p.id)
            if not p.title or not is_http_url(p.url):
                continue
            d = await self.classify(p)
            if not d.relevant or not location_ok(p.location, None, self.settings.targeting):
                continue
            target = p.apply_url or p.url
            ats = detect_ats(target) or detect_ats(p.url) or company.ats
            job, created = self.db.add_job(
                canonical_url=canonicalize(p.url), url=p.url, apply_url=target, source=f"watcher:{company.name}",
                company=company.name, title=p.title, location=p.location or None, role_type=d.role_type, ats=ats,
                external_id=external_id(p.url) or f"{company.ats}:{p.id.lower()}",
                dedupe_key=dedupe_key(company.name, p.title), description=p.description[:MAX_DESCRIPTION] or None,
                posted_at=p.posted_at, status=JobStatus.QUEUED,
            )
            if created:
                new_jobs.append(job)
        self._save_seen(company.ats, company.board, seen)
        return new_jobs

    async def poll(self) -> list[Job]:
        cfg = self.settings.sources.watcher
        if not cfg.enabled or not cfg.companies:
            return []
        client = self._client or httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=10.0), follow_redirects=True,
            headers={"User-Agent": self.settings.rate_limits.user_agent})
        found: list[Job] = []
        try:
            for company in cfg.companies:
                try:
                    found.extend(await self.poll_company(client, company))
                except Exception as e:  # noqa: BLE001 - one broken board must not stop the rest
                    log.warning("watcher: %s (%s/%s) failed: %s", company.name, company.ats, company.board,
                                type(e).__name__)
                    self.db.log_event(None, "watcher_error", f"{company.name}: {type(e).__name__}")
        finally:
            if self._client is None:
                await client.aclose()
        return found
