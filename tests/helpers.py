"""Shared test helpers for running handlers against mock sites."""

from __future__ import annotations

from contextlib import asynccontextmanager

from agents.browser import BrowserManager, PageAdapter, SubmitGuard
from agents.router import Router
from ats.base import AppContext
from core.urls import canonicalize, detect_ats
from services.answer_bank import AnswerBank


def add_job(db, url, company="Acme", title="Software Engineer Intern", role_type="swe"):
    job, _ = db.add_job(canonical_url=canonicalize(url), url=url, source="test", company=company, title=title,
                        role_type=role_type, ats=detect_ats(url))
    return job


@asynccontextmanager
async def browser_page(settings):
    mgr = BrowserManager(settings)
    try:
        page = await mgr.new_page()
        yield PageAdapter(page, settings)
    finally:
        await mgr.close()


def make_ctx(settings, db, profile, adapter, job, *, local=None, codex=None, bank=None):
    bank = bank or AnswerBank(settings.answer_bank_path)
    router = Router(settings, db, profile, bank, local=local, codex=codex)
    return AppContext(settings=settings, db=db, job=db.get_job(job.id), page=adapter, profile=profile, router=router,
                      guard=SubmitGuard(settings), resume=profile.resume_path(job.role_type or "swe", settings),
                      local=local, codex=codex)
