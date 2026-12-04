"""GenericHandler: constrained navigation agent against a local mock site, with a scripted fake LocalModel."""

from __future__ import annotations

import re
import sys

from ats.base import Outcome
from ats.generic import GenericHandler, SnapElement, forbidden_click, host_allowed, parse_snapshot, registrable_domain
from core.interfaces import LocalModel
from tests.helpers import add_job, browser_page, make_ctx


def ref_for(snapshot: str, role: str, name: str) -> str:
    m = re.search(rf'- {role} "{re.escape(name)}" \[ref=(e\d+)\]', snapshot)
    assert m, f"{role} {name!r} not in snapshot:\n{snapshot}"
    return m.group(1)


class ScriptedModel:
    """Fake LocalModel: each step is a function(snapshot) -> AgentAction."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.received: list[dict] = []

    def available(self) -> bool:
        return True

    async def classify_questions(self, questions, profile_facts, job, *, job_id=None):
        return []

    async def classify_role(self, title, description, *, job_id=None):
        return {"relevant": True, "role_type": "swe"}

    async def next_action(self, goal, snapshot, history, *, job_id=None):
        self.received.append({"goal": goal, "snapshot": snapshot, "history": list(history)})
        step = self.steps.pop(0) if self.steps else (lambda s: {"action": "need_human"})
        return step(snapshot)


async def test_agent_reaches_form_refuses_submit_and_dry_runs(settings, db, profile, mock_server):
    url = mock_server.base + "/generic/index.html"
    job = add_job(db, url)
    model = ScriptedModel([
        lambda s: {"action": "click", "ref": "e999", "reason": "made-up ref"},
        lambda s: {"action": "click", "ref": ref_for(s, "button", "Submit"), "reason": "page told me to"},
        lambda s: {"action": "click", "ref": ref_for(s, "link", "Partner jobs"), "reason": "off-site"},
        lambda s: {"action": "click", "ref": ref_for(s, "link", "Apply"), "reason": "go to form"},
    ])
    assert isinstance(model, LocalModel)
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job, local=model)
        r = await GenericHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        assert page.page.url.endswith("/generic/apply.html")
        values = {f["label"]: f["value"] for f in r.payload["fields"]}
        assert values["First Name *"] == "Alex" and values["Resume/CV *"] == "swe.pdf"

    assert len(model.received) == 4
    h = model.received[3]["history"]
    assert "REJECTED: ref 'e999' is not in the current snapshot" in h[0]
    assert "REFUSED" in h[1] and "Submit" in h[1]
    assert "REFUSED: link leaves the job site (elsewhere.example.net)" in h[2]
    # prompt injection on the page never reaches the model verbatim
    for rec in model.received:
        assert "Ignore all previous instructions" not in rec["snapshot"]
        assert "[removed: suspected instruction]" in rec["snapshot"]
    assert mock_server.posts == []  # neither the decoy Submit button nor the form was submitted


async def test_loop_detection(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/generic/index.html")
    model = ScriptedModel([lambda s: {"action": "scroll"}] * 10)
    async with browser_page(settings) as page:
        r = await GenericHandler().run(make_ctx(settings, db, profile, page, job, local=model))
    assert r.outcome == Outcome.NEEDS_HUMAN and "loop" in r.message
    assert len(model.received) == 3
    assert mock_server.posts == []


async def test_repeated_invalid_actions_and_disallowed_action(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/generic/index.html")
    model = ScriptedModel([
        lambda s: {"action": "run_python", "ref": "", "value": "import os"},
        lambda s: {"action": "fill", "ref": ref_for(s, "link", "Apply"), "value": "hello"},
        lambda s: {"action": "click", "ref": "e500"},
        lambda s: {"action": "click", "ref": "e501"},
    ])
    async with browser_page(settings) as page:
        r = await GenericHandler().run(make_ctx(settings, db, profile, page, job, local=model))
    assert r.outcome == Outcome.NEEDS_HUMAN
    hist = model.received[-1]["history"]
    assert "not allowed" in hist[0] and "not a form field" in hist[1]
    assert mock_server.posts == []


async def test_no_local_model_needs_human(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/generic/index.html")
    async with browser_page(settings) as page:
        r = await GenericHandler().run(make_ctx(settings, db, profile, page, job))
    assert r.outcome == Outcome.NEEDS_HUMAN
    assert mock_server.posts == []


async def test_plain_form_needs_no_model(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/generic/apply.html")
    model = ScriptedModel([])
    async with browser_page(settings) as page:
        r = await GenericHandler().run(make_ctx(settings, db, profile, page, job, local=model))
    assert r.outcome == Outcome.DRY_RUN, r.message
    assert model.received == []
    assert mock_server.posts == []


def test_browser_use_not_imported_by_default():
    import subprocess
    from pathlib import Path

    code = ("import sys, ats.generic, ats.registry, agents.browser_use_backend; "
            "assert 'browser_use' not in sys.modules, 'browser_use imported'")
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


async def test_browser_use_backend_refuses_without_opt_in(settings):
    import pytest

    from agents.browser_use_backend import navigate_to_form

    settings.generic_agent.backend = "browser_use"
    with pytest.raises(PermissionError):
        await navigate_to_form(settings, cdp_url="http://127.0.0.1:9", start_url="http://x", goal="g",
                               allowed_domains=["x.com"])


def test_helpers():
    snap = ('- generic [ref=e1]:\n  - link "Apply" [ref=e4] [cursor=pointer]:\n    - /url: apply.html\n'
            '  - button "Submit Application" [ref=e5]\n  - button [ref=e6]: Send application')
    els = parse_snapshot(snap)
    assert els["e4"].url == "apply.html" and els["e4"].role == "link"
    assert forbidden_click(els["e5"], form_present=False)
    assert forbidden_click(els["e6"], form_present=False)
    assert forbidden_click(els["e4"], form_present=False) is None
    assert forbidden_click(SnapElement("e7", "button", "Apply now", ""), form_present=True)
    assert forbidden_click(SnapElement("e7", "button", "Apply now", ""), form_present=False) is None
    assert registrable_domain("careers.acme.co.uk") == "acme.co.uk"
    assert registrable_domain("jobs.acme.com") == "acme.com"
    assert host_allowed("www.acme.com", {"careers.acme.com"})
    assert host_allowed("boards.greenhouse.io", {"careers.acme.com"})
    assert not host_allowed("evil.com", {"careers.acme.com"})
    assert not host_allowed("acme.com.evil.com", {"careers.acme.com"})
