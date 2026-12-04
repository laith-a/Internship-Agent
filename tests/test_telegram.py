"""Offline tests for the Telegram service: handlers are called directly with fake updates and a fake bot."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agents.router import Router
from core.models import JobStatus
from services.answer_bank import AnswerBank
from services.telegram import (
    CHUNK_LIMIT,
    TELEGRAM_LIMIT,
    NullNotifier,
    TelegramService,
    build_notifier,
    split_message,
)
from tests.helpers import add_job

ME = 4242
STRANGER = 999


class FakeBot:
    def __init__(self, fail: bool = False):
        self.sent: list[dict] = []
        self.fail = fail
        self._next = 100

    async def send_message(self, chat_id, text, reply_markup=None, parse_mode=None):
        if self.fail:
            raise ConnectionError("network down")
        assert len(text) <= TELEGRAM_LIMIT
        self._next += 1
        self.sent.append({"chat_id": chat_id, "text": text, "markup": reply_markup, "id": self._next})
        return SimpleNamespace(message_id=self._next)

    def buttons(self, i=-1) -> list[tuple[str, str]]:
        m = self.sent[i]["markup"]
        return [(b.text, b.callback_data) for row in m.inline_keyboard for b in row] if m else []


class FakeQuery:
    def __init__(self, data):
        self.data = data
        self.answered = False
        self.edits: list[str] = []

    async def answer(self, *a, **k):
        self.answered = True

    async def edit_message_text(self, text, **k):
        self.edits.append(text)


def cb_update(data, user=ME):
    return SimpleNamespace(effective_user=SimpleNamespace(id=user), callback_query=FakeQuery(data))


def msg_update(text, user=ME, reply_to=None):
    reply = SimpleNamespace(message_id=reply_to) if reply_to is not None else None
    return SimpleNamespace(effective_user=SimpleNamespace(id=user),
                           effective_message=SimpleNamespace(text=text, reply_to_message=reply))


def ctx(*args):
    return SimpleNamespace(args=list(args))


@pytest.fixture
def svc(settings, db, profile):
    settings.telegram.authorized_user_id = ME
    router = Router(settings, db, profile, AnswerBank(settings.answer_bank_path))
    changes = []
    s = TelegramService(settings, db, router, on_change=lambda: changes.append(1), bot=FakeBot())
    s.min_interval_s = 0
    s.changes = changes  # type: ignore[attr-defined]
    return s


def waiting_job(db, url="https://boards.greenhouse.io/acme/jobs/1"):
    job = add_job(db, url)
    db.set_status(job.id, JobStatus.WAITING_INPUT, "needs answers")
    return job


def test_refuses_without_authorized_user(settings, db):
    settings.telegram.authorized_user_id = 0
    with pytest.raises(ValueError):
        TelegramService(settings, db, None, bot=FakeBot())
    settings.telegram.enabled = True
    assert isinstance(build_notifier(settings, db, None), NullNotifier)
    settings.telegram.enabled = False
    assert isinstance(build_notifier(settings, db, None), NullNotifier)


async def test_unauthorized_users_are_ignored(svc, db):
    job = waiting_job(db)
    qid = db.add_question(job.id, "color", "Favorite color?", "radio", ["Red", "Blue"], "personal")
    appr = db.create_approval(job.id, {"job": {}, "fields": []})
    bot = svc._bot
    await svc.flush_pending()
    sent_before = len(bot.sent)

    q = cb_update(f"qa:{qid}:1", user=STRANGER)
    await svc.on_callback(q, ctx())
    await svc.on_callback(cb_update(f"ap:{appr}:1", user=STRANGER), ctx())
    await svc.on_text(msg_update("Blue", user=STRANGER, reply_to=bot.sent[0]["id"]), ctx())
    await svc.cmd_pause(msg_update("/pause", user=STRANGER), ctx())
    await svc.cmd_status(msg_update("/status", user=STRANGER), ctx())
    await svc.cmd_answer(msg_update("/answer", user=STRANGER), ctx(str(qid), "Blue"))
    await svc.cmd_approve(msg_update("/approve", user=STRANGER), ctx(str(appr)))
    await svc.cmd_skip(msg_update("/skip", user=STRANGER), ctx(str(job.id)))

    assert len(bot.sent) == sent_before  # never answered
    assert not q.callback_query.answered and q.callback_query.edits == []
    assert db.get_question(qid)["status"] == "pending"
    assert db.get_approval(appr)["status"] == "pending"
    assert not db.is_paused()
    assert db.get_job(job.id).status == "waiting_input"
    assert db.kv_get(f"tg:scope:{qid}") is None
    assert db.query_one("SELECT COUNT(*) n FROM events WHERE kind='telegram_unauthorized'")["n"] >= 8


async def test_option_button_scope_once_and_requeue(svc, db, settings):
    job = waiting_job(db)
    qid = db.add_question(job.id, "color", "Favorite color?", "radio", ["Red", "Blue"], "personal", "not in profile")
    bot = svc._bot
    await svc.flush_pending()
    msg = bot.sent[-1]
    assert msg["chat_id"] == ME
    assert msg["text"].startswith("❓ Acme – Software Engineer Intern")
    assert "Favorite color?" in msg["text"] and "(personal/not in profile)" in msg["text"]
    assert bot.buttons() == [("Red", f"qa:{qid}:0"), ("Blue", f"qa:{qid}:1")]
    assert db.get_question(qid)["telegram_message_id"] == msg["id"]
    await svc.flush_pending()
    assert len(bot.sent) == 1  # not re-sent

    await svc.on_callback(cb_update(f"qa:{qid}:1"), ctx())
    assert bot.buttons() == [("This application only", f"qs:{qid}:once"), ("Save permanently", f"qs:{qid}:always")]
    assert json.loads(db.kv_get(f"tg:scope:{qid}"))["answer"] == "Blue"  # survives restarts

    q = cb_update(f"qs:{qid}:once")
    await svc.on_callback(q, ctx())
    row = db.get_question(qid)
    assert row["status"] == "answered" and row["answer"] == "Blue" and row["scope"] == "job"
    assert not settings.answer_bank_path.exists()
    assert db.kv_get(f"tg:scope:{qid}") is None
    assert db.get_job(job.id).status == "queued" and db.get_job(job.id).next_attempt_at == 0
    assert svc.changes == [1]
    assert "queued again" in q.callback_query.edits[-1]


async def test_free_text_reply_scope_always_saves_to_bank(svc, db, settings):
    job = waiting_job(db)
    q1 = db.add_question(job.id, "why", "Why do you want to work here?", "textarea", [], "complex")
    q2 = db.add_question(job.id, "color", "Favorite color?", "radio", ["Red", "Blue"], "personal")
    bot = svc._bot
    await svc.flush_pending()
    q1_msg = db.get_question(q1)["telegram_message_id"]

    await svc.on_text(msg_update("I love the mission.", reply_to=q1_msg), ctx())
    await svc.on_callback(cb_update(f"qs:{q1}:always"), ctx())
    assert db.get_question(q1)["scope"] == "global"
    bank = json.loads(settings.answer_bank_path.read_text())
    assert "I love the mission." in json.dumps(bank)
    assert db.get_job(job.id).status == "waiting_input"  # q2 still pending
    assert svc.changes == []

    # /answer with free text for a choice question must match an option
    await svc.cmd_answer(msg_update("/answer"), ctx(str(q2), "purple"))
    assert "not one of the options" in bot.sent[-1]["text"]
    await svc.cmd_answer(msg_update("/answer"), ctx(str(q2), "blue"))
    await svc.on_callback(cb_update(f"qs:{q2}:once"), ctx())
    assert db.get_question(q2)["answer"] == "Blue"
    assert db.get_job(job.id).status == "queued"
    assert svc.changes == [1]


async def test_legal_questions_never_saved_permanently(svc, db, settings):
    job = waiting_job(db)
    qid = db.add_question(job.id, "certify", "I certify the information is true", "checkbox", ["Yes"], "legal")
    bot = svc._bot
    await svc.flush_pending()
    await svc.on_callback(cb_update(f"qa:{qid}:0"), ctx())
    assert bot.buttons() == [("This application only", f"qs:{qid}:once")]
    assert "will not be saved" in bot.sent[-1]["text"]
    # a forged "always" callback is downgraded to once
    await svc.on_callback(cb_update(f"qs:{qid}:always"), ctx())
    row = db.get_question(qid)
    assert row["status"] == "answered" and row["scope"] == "job"
    assert not settings.answer_bank_path.exists()


async def test_scope_without_pending_answer_is_rejected(svc, db):
    job = waiting_job(db)
    qid = db.add_question(job.id, "x", "X?", "text", [], "personal")
    q = cb_update(f"qs:{qid}:once")
    await svc.on_callback(q, ctx())
    assert "answer it again" in q.callback_query.edits[-1]
    assert db.get_question(qid)["status"] == "pending"


async def test_approval_buttons_and_commands(svc, db):
    job = add_job(db, "https://boards.greenhouse.io/acme/jobs/2")
    db.set_status(job.id, JobStatus.WAITING_APPROVAL)
    payload = {"job": {"id": job.id, "company": "Acme", "title": "SWE Intern", "url": job.url},
               "fields": [{"label": "First Name", "value": "Alex", "source": "profile"},
                          {"label": "Essay", "value": "x" * 2000, "source": "codex"}]}
    a1 = db.create_approval(job.id, payload)
    bot = svc._bot
    await svc.flush_pending()
    text = bot.sent[-1]["text"]
    assert "First Name: Alex" in text and "x" * 400 not in text  # long values truncated
    assert bot.buttons() == [("✅ Approve", f"ap:{a1}:1"), ("❌ Reject", f"ap:{a1}:0")]
    assert db.get_approval(a1)["telegram_message_id"] == bot.sent[-1]["id"]

    q = cb_update(f"ap:{a1}:1")
    await svc.on_callback(q, ctx())
    assert db.get_approval(a1)["status"] == "approved"
    assert db.get_job(job.id).status == "approved"
    assert svc.changes == [1]
    q2 = cb_update(f"ap:{a1}:0")  # second tap: already decided
    await svc.on_callback(q2, ctx())
    assert db.get_approval(a1)["status"] == "approved" and "not pending" in q2.callback_query.edits[-1]

    job2 = add_job(db, "https://boards.greenhouse.io/acme/jobs/3")
    a2 = db.create_approval(job2.id, {"job": {}, "fields": []})
    await svc.cmd_reject(msg_update("/reject"), ctx(str(a2)))
    assert db.get_approval(a2)["status"] == "rejected"
    assert db.get_job(job2.id).status == "rejected"


async def test_long_approval_is_split(svc, db):
    job = add_job(db, "https://boards.greenhouse.io/acme/jobs/4")
    fields = [{"label": f"Question {i} " + "q" * 100, "value": "v" * 300, "source": "profile"} for i in range(40)]
    aid = db.create_approval(job.id, {"job": {"company": "Acme", "title": "Intern"}, "fields": fields})
    bot = svc._bot
    await svc.flush_pending()
    assert len(bot.sent) >= 3
    assert all(len(m["text"]) <= CHUNK_LIMIT for m in bot.sent)
    assert all(m["markup"] is None for m in bot.sent[:-1]) and bot.buttons() == [("✅ Approve", f"ap:{aid}:1"),
                                                                                 ("❌ Reject", f"ap:{aid}:0")]
    assert db.get_approval(aid)["telegram_message_id"] == bot.sent[-1]["id"]


def test_split_message():
    text = "\n".join(f"line {i} " + "a" * 90 for i in range(200))
    parts = split_message(text)
    assert len(parts) > 1 and all(len(p) <= CHUNK_LIMIT for p in parts)
    assert "\n".join(parts) == text
    huge = "b" * 9000
    parts = split_message(huge)
    assert [len(p) for p in parts] == [4000, 4000, 1000] and "".join(parts) == huge
    assert split_message("short") == ["short"]


async def test_commands(svc, db):
    bot = svc._bot
    j1 = add_job(db, "https://boards.greenhouse.io/acme/jobs/10")
    j2 = add_job(db, "https://boards.greenhouse.io/acme/jobs/11", company="Beta")
    await svc.cmd_pause(msg_update("/pause"), ctx())
    assert db.is_paused()
    await svc.cmd_status(msg_update("/status"), ctx())
    assert "Paused" in bot.sent[-1]["text"] and "queued 2" in bot.sent[-1]["text"]
    await svc.cmd_resume(msg_update("/resume"), ctx())
    assert not db.is_paused()
    await svc.cmd_queue(msg_update("/queue"), ctx())
    assert f"#{j1.id} Acme" in bot.sent[-1]["text"] and f"#{j2.id} Beta" in bot.sent[-1]["text"]
    await svc.cmd_skip(msg_update("/skip"), ctx(str(j2.id)))
    assert db.get_job(j2.id).status == "skipped"
    db.update_job(j1.id, attempts=3)
    db.set_status(j1.id, JobStatus.FAILED, "boom")
    await svc.cmd_retry(msg_update("/retry"), ctx(str(j1.id)))
    assert db.get_job(j1.id).status == "queued" and db.get_job(j1.id).attempts == 0
    await svc.cmd_help(msg_update("/help"), ctx())
    assert "/status" in bot.sent[-1]["text"]
    await svc.cmd_skip(msg_update("/skip"), ctx("abc"))
    assert "Usage" in bot.sent[-1]["text"]


async def test_notify_swallows_network_errors_and_retries(svc, db):
    svc._bot.fail = True
    await svc.notify("MFA needed for Acme")  # must not raise
    job = waiting_job(db)
    qid = db.add_question(job.id, "x", "X?", "text", [], "personal")
    await svc.flush_pending()
    assert db.get_question(qid)["telegram_message_id"] is None  # retried later
    svc._bot.fail = False
    await svc.flush_pending()
    texts = [m["text"] for m in svc._bot.sent]
    assert texts[0] == "MFA needed for Acme" and "X?" in texts[1]
    assert db.get_question(qid)["telegram_message_id"] is not None


async def test_null_notifier():
    n = NullNotifier()
    await n.start()
    await n.notify("hello")
    await n.flush_pending()
    await n.stop()
