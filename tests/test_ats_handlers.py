"""Dedicated ATS handlers against local mock sites that imitate each platform's DOM.

Mock URLs are on 127.0.0.1, so handlers are instantiated directly (url_patterns are tested separately).
Nothing here touches a real job site.
"""

from __future__ import annotations

import pytest

from ats.ashby import AshbyHandler
from ats.base import Outcome
from ats.greenhouse import GreenhouseHandler
from ats.icims import ICIMSHandler
from ats.lever import LeverHandler
from ats.smartrecruiters import SmartRecruitersHandler
from ats.workday import WorkdayHandler
from tests.helpers import add_job, browser_page, make_ctx


def values_of(result) -> dict[str, str]:
    return {f["label"]: f["value"] for f in result.payload["fields"]}


def answer_pending(ctx, db, job, answers: dict[str, str]) -> list[str]:
    """Answer every pending question whose label contains a key of `answers`. Returns the labels."""
    pending = db.pending_questions(job.id)
    labels = []
    for q in pending:
        labels.append(q["label"])
        for key, value in answers.items():
            if key.lower() in q["label"].lower():
                ctx.router.save_user_answer(q["id"], value, "once")
                break
        else:
            raise AssertionError(f"unexpected pending question: {q['label']}")
    return labels


# ------------------------------------------------------------------------------ Greenhouse
async def test_greenhouse_dry_run(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/greenhouse/acme/jobs/4012345/")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await GreenhouseHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        assert answer_pending(ctx, db, job, {"office": "Austin"}) == ["Which office would you prefer?*"]

        ctx = make_ctx(settings, db, profile, page, job)
        r = await GreenhouseHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        v = values_of(r)
        assert v["First Name*"] == "Alex"
        assert v["Last Name*"] == "Rivera"
        assert v["Email*"] == "alex.rivera@example.com"
        assert v["Phone"] == "555-201-3344"
        assert v["Resume/CV*"] == "swe.pdf"
        assert v["LinkedIn Profile"] == "https://linkedin.com/in/alex-rivera-example"
        assert v["Are you legally authorized to work in the United States?*"] == "Yes"
        assert v["Will you now or in the future require sponsorship for employment visa status?*"] == "No"
        assert v["Which office would you prefer?*"] == "Austin"
        assert v["Gender"] == "Decline To Self Identify"  # profile EEO default: decline
        assert v["Veteran Status"] == "I don't wish to answer"
        assert "Cover Letter" not in v  # optional file left blank
        p = page.page
        assert await p.locator("input[name=question_30002]").input_value() == "Yes"
        assert await p.locator("input[name=question_30003]").input_value() == "No"
        assert await p.locator("input[name=question_30004]").input_value() == "Austin"
        assert await p.locator("#resume").evaluate("e => e.files[0].name") == "swe.pdf"
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ Lever
LEVER_POSTING = "/lever/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f/"


async def test_lever_dry_run(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + LEVER_POSTING)
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await LeverHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        assert answer_pending(ctx, db, job, {"programming language": "Python"}) == [
            "What is your favorite programming language?✱"]

        ctx = make_ctx(settings, db, profile, page, job)
        r = await LeverHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        assert page.page.url.endswith("/apply/")
        v = values_of(r)
        assert v["Full name✱"] == "Alex Rivera"
        assert v["Email✱"] == "alex.rivera@example.com"
        assert v["Phone"] == "555-201-3344"
        assert v["ATTACH RESUME/CV"] == "swe.pdf"
        assert v["Current company"] == "University of Texas at Austin"
        assert v["LinkedIn URL"] == "https://linkedin.com/in/alex-rivera-example"
        assert v["GitHub URL"] == "https://github.com/alexr-example"
        assert v["Are you legally authorized to work in the United States?✱"] == "Yes"
        assert v["What is your favorite programming language?✱"] == "Python"
        assert v["Gender"] == "Decline to self-identify"
        assert v["Veteran status"] == "Decline to self-identify"
        assert "Additional information" not in v  # optional essay left blank
        p = page.page
        assert await p.locator("input[name='name']").input_value() == "Alex Rivera"
        assert await p.locator("input[name='cards[7c1d][field0]'][value=Yes]").is_checked()
        assert await p.locator("select[name='eeo[race]']").input_value() == "Decline to self-identify"
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ Ashby
ASHBY_POSTING = "/ashby/acme/8d4c2b1a-5e6f-4a7b-8c9d-0e1f2a3b4c5d/"


async def test_ashby_dry_run_with_yes_no_buttons(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + ASHBY_POSTING)
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await AshbyHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        pending = db.pending_questions(job.id)
        assert [(q["label"], q["kind"]) for q in pending] == [("Have you participated in a hackathon?", "radio")]
        answer_pending(ctx, db, job, {"hackathon": "Yes"})

        ctx = make_ctx(settings, db, profile, page, job)
        r = await AshbyHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        assert page.page.url.endswith("/application/")
        v = values_of(r)
        assert v["Name"] == "Alex Rivera"
        assert v["Email"] == "alex.rivera@example.com"
        assert v["Resume"] == "swe.pdf"
        assert v["Phone Number"] == "555-201-3344"
        assert v["Are you legally authorized to work in the United States?"] == "Yes"
        assert v["Will you now or in the future require visa sponsorship?"] == "No"
        assert v["Have you participated in a hackathon?"] == "Yes"
        p = page.page
        q = lambda name, text: p.locator(f"[data-name={name}] button", has_text=text)  # noqa: E731
        assert await q("d4a1", "Yes").get_attribute("aria-pressed") == "true"
        assert await q("e5b2", "No").get_attribute("aria-pressed") == "true"
        assert await q("e5b2", "Yes").get_attribute("aria-pressed") == "false"
        assert await q("f6c3", "Yes").get_attribute("aria-pressed") == "true"
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ Workday
@pytest.fixture
def mock_creds(monkeypatch):
    # Credentials for the 127.0.0.1 mock host, read through core.credentials.get_site_credentials.
    monkeypatch.setenv("SITE_127_0_0_1_USERNAME", "alex.workday@example.com")
    monkeypatch.setenv("SITE_127_0_0_1_PASSWORD", "mock-password-not-real")


async def test_workday_multi_step_dry_run(settings, db, profile, mock_server, mock_creds):
    job = add_job(db, mock_server.base + "/workday/job.html")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await WorkdayHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        assert answer_pending(ctx, db, job, {"phone device type": "Mobile"}) == ["Phone Device Type*"]
        p = page.page
        assert await p.evaluate("window.__signedInAs") == "alex.workday@example.com"
        assert await p.evaluate("window.__accountCreated") is None

        # Second run gets past My Information; the terms checkbox is a legal certification -> asks you.
        ctx = make_ctx(settings, db, profile, page, job)
        r = await WorkdayHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        pending = [q for q in db.pending_questions(job.id)]
        assert [(q["label"], q["category"]) for q in pending] == [
            ("Yes, I have read and consent to the terms and conditions*", "legal")]
        assert not await p.locator("#input-19").is_checked()  # never ticked on its own
        answer_pending(ctx, db, job, {"terms and conditions": "Yes"})

        ctx = make_ctx(settings, db, profile, page, job)
        r = await WorkdayHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        assert await p.locator('[data-automation-id="pageHeader"]').inner_text() == "Review"
        v = values_of(r)
        assert v["Have you previously worked for Acme?*"] == "No"
        assert v["Country*"] == "United States of America"
        assert v["First Name*"] == "Alex"
        assert v["Last Name*"] == "Rivera"
        assert v["City*"] == "Austin"
        assert v["State*"] == "Texas"
        assert v["Postal Code"] == "78701"
        assert v["Email*"] == "alex.rivera@example.com"
        assert v["Phone Device Type*"] == "Mobile"
        assert v["Phone Number*"] == "555-201-3344"
        assert v["School or University*"] == "University of Texas at Austin"
        assert v["Degree*"] == "Bachelor of Science (BS)"
        assert v["Resume/CV"] == "swe.pdf"
        assert v["LinkedIn"] == "https://linkedin.com/in/alex-rivera-example"
        assert v["Are you legally authorized to work in the country in which this job is located?*"] == "Yes"
        assert v["Will you now or in the future require sponsorship for employment visa status (e.g. H-1B)?*"] == "No"
        assert v["Are you at least 18 years of age?*"] == "Yes"
        assert v["Gender"] == "I do not wish to self-identify"
        assert v["Yes, I have read and consent to the terms and conditions*"] == "checked"
        assert v["Name*"] == "Alex Rivera"
        assert v["Please check one of the boxes below: Disability Status"] == "I do not want to answer"
        assert await p.locator("#input-12").inner_text() == "Bachelor of Science (BS)"
        assert await p.locator("#wd-file").evaluate("e => e.files[0].name") == "swe.pdf"
    assert mock_server.posts == []


async def test_workday_without_credentials_needs_human(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/workday/job.html")
    async with browser_page(settings) as page:
        r = await WorkdayHandler().run(make_ctx(settings, db, profile, page, job))
        assert r.outcome == Outcome.NEEDS_HUMAN, r.message
        assert "never created" in r.message
        assert await page.page.evaluate("window.__accountCreated") is None
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ iCIMS
async def test_icims_iframe_dry_run(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/icims/job.html")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await ICIMSHandler().run(ctx)
        # Email gate: the privacy-policy checkbox is a legal consent -> you decide.
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        assert answer_pending(ctx, db, job, {"privacy policy": "Yes"}) == ["I have read and accept the privacy policy*"]

        ctx = make_ctx(settings, db, profile, page, job)
        r = await ICIMSHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        assert answer_pending(ctx, db, job, {"driver's license": "No"}) == ["Do you have a valid driver's license?*"]

        ctx = make_ctx(settings, db, profile, page, job)
        r = await ICIMSHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        v = values_of(r)
        assert v["Email Address*"] == "alex.rivera@example.com"  # email gate
        assert v["I have read and accept the privacy policy*"] == "checked"
        assert v["First Name*"] == "Alex"
        assert v["Last Name*"] == "Rivera"
        assert v["Email*"] == "alex.rivera@example.com"
        assert v["Phone Number*"] == "555-201-3344"
        assert v["City"] == "Austin"
        assert v["State/Province"] == "TX - Texas"
        assert v["Upload your resume*"] == "swe.pdf"
        assert v["Are you legally authorized to work in the United States?*"] == "Yes"
        assert v["Will you now or in the future require visa sponsorship?*"] == "No"
        assert v["Do you have a valid driver's license?*"] == "No"
        assert not any("Search" in k for k in v)  # portal search box is noise
        frame = page.page.frame_locator("#icims_content_iframe")
        assert await frame.locator("#firstName").input_value() == "Alex"
        assert await frame.locator("#q_auth").input_value() == "Yes"
        assert page.page.url.endswith("/icims/job.html")  # portal page stays; work happened in the iframe
    assert mock_server.posts == []


async def test_icims_existing_account_without_credentials_needs_human(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/icims/job_existing.html")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await ICIMSHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        answer_pending(ctx, db, job, {"privacy policy": "Yes"})
        r = await ICIMSHandler().run(make_ctx(settings, db, profile, page, job))
        assert r.outcome == Outcome.NEEDS_HUMAN, r.message
        assert "login" in r.message
    assert mock_server.posts == []


async def test_icims_existing_account_with_credentials(settings, db, profile, mock_server, mock_creds):
    job = add_job(db, mock_server.base + "/icims/job_existing.html")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        await ICIMSHandler().run(ctx)
        answer_pending(ctx, db, job, {"privacy policy": "Yes"})
        r = await ICIMSHandler().run(make_ctx(settings, db, profile, page, job))
        assert r.outcome == Outcome.NEEDS_INPUT, r.message  # signed in, reached the profile form
        assert [q["label"] for q in db.pending_questions(job.id)] == ["Do you have a valid driver's license?*"]
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ SmartRecruiters
async def test_smartrecruiters_shadow_dom_dry_run(settings, db, profile, mock_server):
    job = add_job(db, mock_server.base + "/smartrecruiters/job.html")
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await SmartRecruitersHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        pending = db.pending_questions(job.id)
        assert [(q["label"], q["category"]) for q in pending] == [("Why do you want to join Acme?*", "complex")]
        answer_pending(ctx, db, job, {"join acme": "I want to build search tools used by millions."})

        ctx = make_ctx(settings, db, profile, page, job)
        r = await SmartRecruitersHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        assert "oneclick-ui" in page.page.url
        v = values_of(r)
        assert v["First name*"] == "Alex"
        assert v["Last name*"] == "Rivera"
        assert v["Email*"] == "alex.rivera@example.com"
        assert v["Confirm your email*"] == "alex.rivera@example.com"
        assert v["Phone number*"] == "555-201-3344"
        assert v["Resume*"] == "swe.pdf"
        assert v["LinkedIn profile"] == "https://linkedin.com/in/alex-rivera-example"
        assert v["Are you legally authorized to work in the United States?*"] == "Yes"
        assert v["Will you now or in the future require visa sponsorship?*"] == "No"
        assert v["Why do you want to join Acme?*"] == "I want to build search tools used by millions."
        p = page.page  # values live inside open shadow roots
        assert await p.locator("spl-input[name=firstName]").evaluate("e => e.value") == "Alex"
        assert await p.locator("spl-radio-group[name=q_auth]").evaluate("e => e.value") == "Yes"
        assert await p.locator("spl-select[name=q_spon]").evaluate("e => e.value") == "No"
        assert await p.locator("spl-dropzone").evaluate("e => e.value") == "swe.pdf"
    assert mock_server.posts == []


# ------------------------------------------------------------------------------ approval gate
async def test_greenhouse_live_run_waits_for_approval(settings, db, profile, mock_server):
    settings.dry_run = False  # local mock site only
    job = add_job(db, mock_server.base + "/greenhouse/acme/jobs/4012345/")
    from services.answer_bank import AnswerBank

    bank = AnswerBank(settings.answer_bank_path)
    bank.save("Which office would you prefer?", "Austin")
    async with browser_page(settings) as page:
        r = await GreenhouseHandler().run(make_ctx(settings, db, profile, page, job, bank=bank))
        assert r.outcome == Outcome.NEEDS_APPROVAL, r.message
        assert mock_server.posts == []
        # Running again without a decision still posts nothing.
        r = await GreenhouseHandler().run(make_ctx(settings, db, profile, page, job, bank=bank))
        assert r.outcome == Outcome.NEEDS_APPROVAL, r.message
        assert mock_server.posts == []
        db.decide_approval(db.latest_approval(job.id)["id"], True)
        r = await GreenhouseHandler().run(make_ctx(settings, db, profile, page, job, bank=bank))
        assert r.outcome == Outcome.SUBMITTED, r.message
    assert len(mock_server.posts) == 1
    body = mock_server.posts[0]["body"].decode()
    assert mock_server.posts[0]["path"] == "/greenhouse/submit"
    assert "first_name=Alex" in body and "question_30004=Austin" in body


# ------------------------------------------------------------------------------ URL patterns / rewrites
HANDLERS = [GreenhouseHandler, LeverHandler, AshbyHandler, WorkdayHandler, ICIMSHandler, SmartRecruitersHandler]

REAL_URLS = {
    "greenhouse": [
        "https://job-boards.greenhouse.io/acme/jobs/4012345",
        "https://boards.greenhouse.io/acme/jobs/4012345?gh_src=abc",
        "https://job-boards.greenhouse.io/embed/job_app?for=acme&token=4012345",
        "https://www.acme.com/careers/open-roles?gh_jid=4012345",
    ],
    "lever": ["https://jobs.lever.co/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f",
              "https://jobs.lever.co/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f/apply?lever-source=LinkedIn"],
    "ashby": ["https://jobs.ashbyhq.com/acme/8d4c2b1a-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
              "https://jobs.ashbyhq.com/acme/8d4c2b1a-5e6f-4a7b-8c9d-0e1f2a3b4c5d/application"],
    "workday": ["https://acme.wd5.myworkdayjobs.com/en-US/External/job/Austin-TX/Software-Engineer-Intern_R12345",
                "https://acme.wd1.myworkdayjobs.com/Acme_Careers/job/Remote/SWE-Intern_JR-0042/apply",
                "https://wd3.myworkdaysite.com/recruiting/acme/External/job/Austin/Intern_R1"],
    "icims": ["https://careers-acme.icims.com/jobs/1234/software-engineer-intern/job",
              "https://uscareers-acme.icims.com/jobs/1234/software-engineer-intern/job?mobile=false&width=1200"],
    "smartrecruiters": ["https://jobs.smartrecruiters.com/Acme/743999012345678-software-engineer-intern",
                        "https://jobs.smartrecruiters.com/oneclick-ui/company/Acme/publication/0b9f8a7e-1234-4cde-9f00-abcdefabcdef"],
}
OTHER_URLS = ["https://www.acme.com/careers/swe-intern", "https://www.linkedin.com/jobs/view/123456",
              "https://notgreenhouse.io.example.com/jobs/1", "https://lever.co.evil.example/acme/x"]


@pytest.mark.parametrize("ats,url", [(a, u) for a, urls in REAL_URLS.items() for u in urls])
def test_url_patterns_match_only_their_platform(ats, url):
    matching = [h.name for h in HANDLERS if h.matches(url)]
    assert matching == [ats], url


@pytest.mark.parametrize("url", OTHER_URLS)
def test_url_patterns_ignore_other_sites(url):
    assert [h.name for h in HANDLERS if h.matches(url)] == []


def test_registry_picks_dedicated_handlers():
    from ats.registry import handler_for

    for ats, urls in REAL_URLS.items():
        for url in urls:
            assert handler_for(url).name == ats


def test_greenhouse_embed_rewrite():
    from ats.greenhouse import board_token_from_sources, embed_job_app_url

    assert board_token_from_sources(["https://boards.greenhouse.io/embed/job_board/js?for=acme"]) == "acme"
    assert board_token_from_sources(["https://job-boards.greenhouse.io/embed/job_board?for=acme&b=x"]) == "acme"
    assert board_token_from_sources(["https://boards.greenhouse.io/acme/jobs/4012345"]) == "acme"
    assert board_token_from_sources(["https://cdn.example.com/x.js"]) is None
    assert (embed_job_app_url("https://www.acme.com/careers?gh_jid=4012345", "acme")
            == "https://job-boards.greenhouse.io/embed/job_app?for=acme&token=4012345")
    assert embed_job_app_url("https://www.acme.com/careers?gh_jid=4012345", None) is None  # token unknown: stay
    assert embed_job_app_url("https://job-boards.greenhouse.io/acme/jobs/1?gh_jid=1", "acme") is None
    assert embed_job_app_url("http://127.0.0.1:8000/greenhouse/acme/jobs/4012345/", "acme") is None


def test_lever_and_ashby_url_rewrites_only_touch_their_hosts():
    from ats.ashby import application_url
    from ats.lever import apply_url

    lever = "https://jobs.lever.co/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f"
    assert apply_url(lever) == lever + "/apply"
    assert apply_url(lever + "/apply") == lever + "/apply"
    assert apply_url(lever + "?lever-source=x") == lever + "/apply?lever-source=x"
    assert apply_url("http://127.0.0.1:8000/lever/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f/") == \
        "http://127.0.0.1:8000/lever/acme/3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f/"
    ashby = "https://jobs.ashbyhq.com/acme/8d4c2b1a-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
    assert application_url(ashby) == ashby + "/application"
    assert application_url(ashby + "/application") == ashby + "/application"
    assert application_url("http://127.0.0.1:8000/ashby/acme/8d4c2b1a-5e6f-4a7b-8c9d-0e1f2a3b4c5d/").endswith("5d/")
