"""Jobright GitHub source, apply-link resolver and manual URL import.

Jobright publishes internship lists as markdown tables in public GitHub READMEs:

    | Company | Job Title | Location | Work Model | Date Posted |
    | ----- | ----- | ----- | ----- | ----- |
    | **[Acme](https://acme.com)** | **[Software Engineer Intern](https://jobright.ai/jobs/info/<24 hex>?utm_source=git)** | Austin, TX | On Site | Dec 03 |
    | ↳ | **[Data Engineer Intern](https://jobright.ai/jobs/info/...)** | Remote | Remote | Dec 02 |

Everything here is deterministic. README text and page text are untrusted data: they are only
parsed into fields, never interpreted as instructions.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

from core.config import Settings, TargetingSettings
from core.models import JobStatus
from core.roles import INTERN, RoleDecision, classify_role
from core.urls import canonicalize, dedupe_key, detect_ats, external_id, host_of, is_http_url
from services.access import RateLimiter, RobotsPolicy
from services.database import Database, Job

log = logging.getLogger(__name__)

RAW_URL = "https://raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md"
CARRY = {"↳", "&#8627;", "->", "⤷"}
LINK = re.compile(r"\[([^\]]*)\]\(\s*(<?)([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_LINK = re.compile(r"<a\s[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.I | re.S)
SEPARATOR = re.compile(r"^:?-{2,}:?$")
CELL_SPLIT = re.compile(r"(?<!\\)\|")
TAG = re.compile(r"<[^>]+>")
BR = re.compile(r"<br\s*/?>|</br>", re.I)

HEADER_ALIASES = {
    "company": "company",
    "job title": "title", "title": "title", "role": "title", "position": "title",
    "location": "location",
    "work model": "work_model",
    "date posted": "date", "date": "date", "posted": "date",
}


# ----------------------------------------------------------------------------- parsing
@dataclass
class JobrightRow:
    company: str
    title: str
    url: str
    location: str = ""
    work_model: str = ""
    date_posted: str = ""
    company_url: str | None = None


def _clean(cell: str) -> str:
    s = BR.sub("; ", cell)
    s = TAG.sub("", s)
    s = s.replace("**", "").replace("__", "").replace("\\|", "|")
    s = re.sub(r"(?<!\w)[*_`]+|[*_`]+(?!\w)", "", s)
    return re.sub(r"\s+", " ", s).strip(" ;")


def _cell(cell: str) -> tuple[str, str | None]:
    """-> (text, url) from a markdown/HTML cell; bold and links are optional."""
    raw = cell.strip()
    m = LINK.search(raw)
    if m:
        return _clean(m.group(1)), m.group(3).strip()
    m = HTML_LINK.search(raw)
    if m:
        return _clean(m.group(2)), m.group(1).strip()
    return _clean(raw), None


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip() for c in CELL_SPLIT.split(s)]


def parse_readme(text: str) -> list[JobrightRow]:
    rows: list[JobrightRow] = []
    columns: dict[str, int] | None = None
    prev_company: str | None = None
    prev_company_url: str | None = None
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            columns = None  # a non-table line ends the current table
            continue
        cells = _split_row(line)
        names = [_clean(c).lower() for c in cells]
        mapped = {HEADER_ALIASES[n]: i for i, n in enumerate(names) if n in HEADER_ALIASES}
        if "company" in mapped and "title" in mapped:
            columns = mapped
            prev_company = prev_company_url = None
            continue
        if columns is None or all(SEPARATOR.match(c.replace(" ", "")) for c in cells if c):
            continue
        try:
            company_cell = cells[columns["company"]]
            title_cell = cells[columns["title"]]
        except IndexError:
            continue  # malformed row
        company, company_url = _cell(company_cell)
        if company in CARRY or company_cell.strip() in CARRY:
            if not prev_company:
                continue
            company, company_url = prev_company, prev_company_url
        title, url = _cell(title_cell)
        if not company or not title or not url or not is_http_url(url):
            continue
        prev_company, prev_company_url = company, company_url

        def col(name: str) -> str:
            i = columns.get(name)  # type: ignore[union-attr]
            return _cell(cells[i])[0] if i is not None and i < len(cells) else ""

        rows.append(JobrightRow(company=company, title=title, url=url, location=col("location"),
                                work_model=col("work_model"), date_posted=col("date"), company_url=company_url))
    return rows


# ----------------------------------------------------------------------------- targeting
def role_hint(repo: str) -> str | None:
    low = repo.lower()
    if "product-management" in low or "product-manager" in low or re.search(r"\bpm\b", low):
        return "pm"
    if "software-engineer" in low or "software-engineering" in low or "swe" in low:
        return "swe"
    return None


def location_ok(location: str | None, work_model: str | None, targeting: TargetingSettings) -> bool:
    if not targeting.locations_include:
        return True
    text = f"{location or ''} {work_model or ''}".lower()
    if targeting.remote_ok and "remote" in text:
        return True
    return any(loc.lower() in text for loc in targeting.locations_include)


def classify_listing(title: str, targeting: TargetingSettings, *, hint: str | None = None,
                     internship_list: bool = True) -> RoleDecision:
    """Classify a title from an internship list (titles there sometimes omit the word 'intern')."""
    t = title if (not internship_list or INTERN.search(title)) else f"{title} (Intern)"
    d = classify_role(t, wanted=list(targeting.role_types), exclude_keywords=targeting.exclude_title_keywords)
    if d.relevant and d.confident:
        return d
    if hint and hint in targeting.role_types and not d.confident:  # confident rejections stand
        return RoleDecision(True, hint, f"role from list ({hint}); title: {d.reason}", confident=False)
    return d


# ----------------------------------------------------------------------------- fetching
def parse_repo_spec(spec: str) -> tuple[str, str, list[str]]:
    """'owner/repo@branch' -> (owner, repo, [branch]); no branch -> try main then master."""
    path, _, branch = spec.strip().partition("@")
    owner, _, repo = path.strip("/").partition("/")
    if not owner or not repo or "/" in repo:
        raise ValueError(f"bad repo spec: {spec!r}")
    return owner, repo, [branch] if branch else ["main", "master"]


@dataclass
class PollResult:
    rows: int = 0
    inserted: list[Job] = field(default_factory=list)
    existing: int = 0
    filtered: int = 0
    errors: list[str] = field(default_factory=list)


class JobrightSource:
    """Source for the orchestrator: ``await JobrightSource(settings, db).poll()`` -> newly inserted jobs."""

    def __init__(self, settings: Settings, db: Database, *, client: httpx.AsyncClient | None = None,
                 limiter: RateLimiter | None = None, robots: RobotsPolicy | Any | None = None):
        self.settings = settings
        self.db = db
        self._client = client
        self.limiter = limiter or RateLimiter(settings.rate_limits)
        self.robots = robots or RobotsPolicy(settings.rate_limits)

    async def _get(self, client: httpx.AsyncClient, url: str) -> str | None:
        if not await self.robots.allowed(url):
            log.info("robots.txt disallows %s", url)
            return None
        await self.limiter.wait(url)
        r = await client.get(url)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.text

    async def fetch_readme(self, client: httpx.AsyncClient, spec: str) -> str | None:
        owner, repo, branches = parse_repo_spec(spec)
        for branch in branches:
            text = await self._get(client, RAW_URL.format(owner=owner, repo=repo, branch=branch))
            if text is not None:
                return text
        return None

    def ingest(self, rows: Iterable[JobrightRow], *, hint: str | None, result: PollResult) -> None:
        t = self.settings.targeting
        for row in rows:
            result.rows += 1
            decision = classify_listing(row.title, t, hint=hint)
            if not decision.relevant or not location_ok(row.location, row.work_model, t):
                result.filtered += 1
                continue
            url = row.url
            canon = canonicalize(url)
            if self.db.find_job_by_canonical(canon):
                result.existing += 1
                continue
            location = row.location + (f" ({row.work_model})" if row.work_model else "")
            job, created = self.db.add_job(
                canonical_url=canon, url=url, source="jobright", company=row.company, title=row.title,
                location=location or None, role_type=decision.role_type, ats=detect_ats(url) or "jobright",
                external_id=external_id(url), dedupe_key=dedupe_key(row.company, row.title),
                posted_at=row.date_posted or None, status=JobStatus.QUEUED,
            )
            if created:
                result.inserted.append(job)
            else:
                result.existing += 1

    async def poll(self) -> list[Job]:
        return (await self.poll_detailed()).inserted

    async def poll_detailed(self) -> PollResult:
        result = PollResult()
        cfg = self.settings.sources.jobright_github
        if not cfg.enabled:
            return result
        client = self._client or httpx.AsyncClient(
            timeout=20, follow_redirects=True, headers={"User-Agent": self.settings.rate_limits.user_agent})
        try:
            for spec in cfg.repos:
                try:
                    text = await self.fetch_readme(client, spec)
                except (httpx.HTTPError, ValueError) as e:
                    log.warning("jobright: failed to fetch %s: %s", spec, e)
                    result.errors.append(f"{spec}: {type(e).__name__}")
                    continue
                if text is None:
                    result.errors.append(f"{spec}: not found or disallowed")
                    continue
                self.ingest(parse_readme(text), hint=role_hint(spec), result=result)
        finally:
            if self._client is None:
                await client.aclose()
        log.info("jobright: %d rows, %d new, %d known, %d filtered", result.rows, len(result.inserted),
                 result.existing, result.filtered)
        return result


# ----------------------------------------------------------------------------- apply-link resolver
APPLY_TEXT = re.compile(r"\bapply\b", re.I)
AVOID_TEXT = re.compile(r"autofill|agent|jobright|sign\s*(in|up)|log\s*in|register|save|share|similar|refer", re.I)
LOGIN_WALL = re.compile(r"(sign|log)\s*(in|up)\s+to\s+(apply|view|continue|see)|create (a|an) (free )?account to", re.I)

CANDIDATES_JS = r"""
(re) => {
  const apply = new RegExp(re, 'i');
  const out = [];
  const els = document.querySelectorAll('a[href], button, [role=button], input[type=button]');
  let i = 0;
  for (const el of els) {
    const text = ((el.innerText || el.value || el.getAttribute('aria-label') || '') + '').trim().slice(0, 200);
    const href = el.tagName === 'A' ? el.href : null;
    const r = el.getBoundingClientRect();
    const visible = !!(r.width || r.height) && getComputedStyle(el).visibility !== 'hidden';
    const isApply = apply.test(text);
    if (!href && !isApply) continue;
    const idx = i++;
    el.setAttribute('data-ia-apply', String(idx));
    out.push({idx, tag: el.tagName.toLowerCase(), text, href, target: el.getAttribute('target') || '',
              type: (el.getAttribute('type') || '').toLowerCase(), inForm: !!el.closest('form'), visible, isApply});
  }
  return out;
}
"""


def _is_jobright(url: str) -> bool:
    h = host_of(url)
    return h == "jobright.ai" or h.endswith(".jobright.ai")


def _external(url: str | None, page_host: str) -> bool:
    if not url or not is_http_url(url) or _is_jobright(url):
        return False
    ats = detect_ats(url)
    return host_of(url) != page_host or (ats is not None and ats != "jobright")


def _score(c: dict[str, Any], page_host: str) -> int:
    href = c.get("href")
    if not _external(href, page_host):
        return -1
    ats = detect_ats(href)  # type: ignore[arg-type]
    score = 0
    if c.get("isApply") and not AVOID_TEXT.search(c.get("text") or ""):
        score += 10
    if ats and ats != "jobright":
        score += 5
    if c.get("visible"):
        score += 1
    return score if score >= 5 else -1  # ATS link or an apply-labelled external link


async def resolve_apply_url(page_adapter: Any, job: Any, *, popup_timeout_ms: int = 8000) -> str | None:
    """Find the employer's application URL on a jobright.ai job page. Never clicks submit controls.

    Returns the canonical URL or None (login wall, nothing found)."""
    page = page_adapter.page
    target = getattr(job, "url", None) or ""
    if target and (not page.url or page.url == "about:blank"):
        await page_adapter.goto(target)  # callers normally navigate first (rate-limited)
    page_host = host_of(page.url)
    try:
        cands: list[dict[str, Any]] = await page.evaluate(CANDIDATES_JS, APPLY_TEXT.pattern)
    except Exception as e:  # noqa: BLE001
        log.warning("resolve_apply_url: page evaluation failed: %s", type(e).__name__)
        return None

    scored = sorted(((s, c) for c in cands if (s := _score(c, page_host)) >= 0), key=lambda x: (-x[0], x[1]["idx"]))
    if scored:
        return canonicalize(scored[0][1]["href"])

    text = ""
    try:
        text = await page_adapter.text(4000)
    except Exception:  # noqa: BLE001
        pass
    if LOGIN_WALL.search(text or ""):
        log.info("resolve_apply_url: login wall on %s", page.url)
        return None

    # Buttons labelled "Apply" without an href: click (never submit-type or form controls) and follow.
    buttons = [c for c in cands if c["isApply"] and not c.get("href") and c.get("visible")
               and not AVOID_TEXT.search(c["text"]) and c.get("type") != "submit"
               and not (c.get("inForm") and c.get("type") != "button")]
    for c in buttons:
        loc = page.locator(f'[data-ia-apply="{c["idx"]}"]').first
        before = page.url
        new_url: str | None = None
        try:
            async with page.context.expect_page(timeout=popup_timeout_ms) as info:
                await loc.click(timeout=5000)
            popup = await info.value
            try:
                await popup.wait_for_load_state("domcontentloaded", timeout=popup_timeout_ms)
            except Exception:  # noqa: BLE001
                pass
            new_url = popup.url
            try:
                await popup.close()
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001 - no popup: maybe same-tab navigation
            if page.url != before:
                new_url = page.url
        if new_url and _external(new_url, page_host):
            return canonicalize(new_url)
        if new_url and _is_jobright(new_url) and re.search(r"login|signin|sign-in|signup|register", new_url, re.I):
            return None
    return None


# ----------------------------------------------------------------------------- manual import
def import_urls(db: Database, lines: Iterable[str], source: str = "manual",
                targeting: TargetingSettings | None = None) -> dict[str, int]:
    """Import URLs (one per line, or CSV 'url,company,title'). Returns counts."""
    counts = {"added": 0, "duplicates": 0, "invalid": 0}
    reader = csv.reader(line for line in lines if line.strip() and not line.lstrip().startswith("#"))
    for row in reader:
        cells = [c.strip() for c in row]
        if not cells or not cells[0]:
            continue
        if cells[0].lower() in ("url", "link"):
            continue  # header
        url = cells[0]
        company = cells[1] if len(cells) > 1 and cells[1] else None
        title = cells[2] if len(cells) > 2 and cells[2] else None
        if not is_http_url(url):
            counts["invalid"] += 1
            continue
        role_type = None
        if title:
            t = targeting or TargetingSettings()
            d = classify_role(title, wanted=list(t.role_types))
            role_type = d.role_type
        _, created = db.add_job(canonical_url=canonicalize(url), url=url, source=source, company=company, title=title,
                                role_type=role_type, ats=detect_ats(url), external_id=external_id(url),
                                dedupe_key=dedupe_key(company, title))
        counts["added" if created else "duplicates"] += 1
    return counts
