"""Pick the handler for a URL. Dedicated ATS handlers first, the generic agent last."""

from __future__ import annotations

from ats.base import ApplicationHandler


def all_handlers() -> list[type[ApplicationHandler]]:
    from ats.ashby import AshbyHandler
    from ats.greenhouse import GreenhouseHandler
    from ats.icims import ICIMSHandler
    from ats.lever import LeverHandler
    from ats.smartrecruiters import SmartRecruitersHandler
    from ats.workday import WorkdayHandler

    return [GreenhouseHandler, LeverHandler, AshbyHandler, WorkdayHandler, ICIMSHandler, SmartRecruitersHandler]


def handler_for(url: str, ats: str | None = None, cdp_url: str | None = None) -> ApplicationHandler:
    handlers = all_handlers()
    if ats:
        for h in handlers:
            if h.name == ats:
                return h()
    for h in handlers:
        if h.matches(url):
            return h()
    from ats.generic import GenericHandler

    return GenericHandler(cdp_url=cdp_url)
