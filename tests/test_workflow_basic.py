from ats.base import ApplicationHandler, Outcome
from tests.helpers import add_job, browser_page, make_ctx


async def test_basic_form_asks_then_completes_in_dry_run(settings, db, profile, mock_server):
    url = mock_server.base + "/basic/apply.html"
    job = add_job(db, url)
    async with browser_page(settings) as page:
        ctx = make_ctx(settings, db, profile, page, job)
        r = await ApplicationHandler().run(ctx)
        assert r.outcome == Outcome.NEEDS_INPUT, r.message
        pending = db.pending_questions(job.id)
        assert [q["label"] for q in pending] == ["What is your favorite color? *"]
        ctx.router.save_user_answer(pending[0]["id"], "Blue", "once")

        ctx = make_ctx(settings, db, profile, page, job)
        r = await ApplicationHandler().run(ctx)
        assert r.outcome == Outcome.DRY_RUN, r.message
        values = {f["label"]: f["value"] for f in r.payload["fields"]}
        assert values["First Name *"] == "Alex"
        assert values["Resume/CV *"] == "swe.pdf"
        assert values["Will you now or in the future require visa sponsorship? *"] == "No"
        assert await page.page.locator("#wa").input_value() == "Yes"
        assert await page.page.locator("input[name=sp][value=n]").is_checked()
    assert mock_server.posts == []  # dry-run: nothing submitted
    assert not settings.answer_bank_path.exists()  # 'once' answers are not saved permanently


async def test_manual_approval_gate(settings, db, profile, mock_server):
    settings.dry_run = False  # local mock site only
    url = mock_server.base + "/basic/apply.html"
    job = add_job(db, url)
    from services.answer_bank import AnswerBank
    bank = AnswerBank(settings.answer_bank_path)
    bank.save("What is your favorite color?", "Blue")
    async with browser_page(settings) as page:
        r = await ApplicationHandler().run(make_ctx(settings, db, profile, page, job, bank=bank))
        assert r.outcome == Outcome.NEEDS_APPROVAL
        assert mock_server.posts == []
        appr = db.latest_approval(job.id)
        db.decide_approval(appr["id"], True)
        r = await ApplicationHandler().run(make_ctx(settings, db, profile, page, job, bank=bank))
        assert r.outcome == Outcome.SUBMITTED, r.message
    assert len(mock_server.posts) == 1
