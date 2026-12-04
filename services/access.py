"""Website access policy: per-domain rate limits and robots.txt.

* Source crawling (job lists, career boards) always honours robots.txt.
* Application pages honour it when `rate_limits.respect_robots_for_applications` is true (default).
* CAPTCHAs and bot walls are never bypassed: they hand control to you.
"""

from __future__ import annotations

import asyncio
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from core.config import RateLimitSettings


def registrable_domain(host: str) -> str:
    parts = host.lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


class RateLimiter:
    def __init__(self, cfg: RateLimitSettings):
        self.cfg = cfg
        self._last: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def interval_for(self, host: str) -> float:
        host = host.lower()
        for dom, interval in self.cfg.per_domain_min_interval_s.items():
            if host == dom or host.endswith("." + dom):
                return interval
        return self.cfg.default_min_interval_s

    async def wait(self, url: str) -> float:
        host = (urlsplit(url).hostname or "").lower()
        key = registrable_domain(host)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            interval = self.interval_for(host)
            delay = self._last.get(key, 0) + interval - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._last[key] = time.monotonic()
            return max(delay, 0)

    def penalize(self, url: str, seconds: float) -> None:
        """Push the next request out (e.g. after HTTP 429)."""
        key = registrable_domain((urlsplit(url).hostname or "").lower())
        self._last[key] = time.monotonic() + seconds


class RobotsPolicy:
    def __init__(self, cfg: RateLimitSettings, ttl_s: float = 6 * 3600,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self.transport = transport
        self.ttl_s = ttl_s
        self._cache: dict[str, tuple[float, RobotFileParser | None]] = {}

    async def _parser(self, url: str) -> RobotFileParser | None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        hit = self._cache.get(origin)
        if hit and time.time() - hit[0] < self.ttl_s:
            return hit[1]
        parser: RobotFileParser | None = RobotFileParser()
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=True, transport=self.transport,
                                         headers={"User-Agent": self.cfg.user_agent}) as client:
                r = await client.get(origin + "/robots.txt")
            if r.status_code in (401, 403):
                parser.parse(["User-agent: *", "Disallow: /"])  # type: ignore[union-attr]
            elif r.status_code >= 400:
                parser = None  # no robots.txt -> allowed
            else:
                parser.parse(r.text.splitlines())  # type: ignore[union-attr]
        except httpx.HTTPError:
            parser = None  # unreachable robots.txt: do not block, the page fetch will surface errors
        self._cache[origin] = (time.time(), parser)
        return parser

    async def allowed(self, url: str) -> bool:
        parser = await self._parser(url)
        if parser is None:
            return True
        return parser.can_fetch(self.cfg.robots_agent_name, url) and parser.can_fetch("*", url)
