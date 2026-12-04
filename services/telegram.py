"""Telegram notifier: questions, approvals, alerts and remote control.

Security model
--------------
* Exactly one Telegram user may talk to the bot (``telegram.authorized_user_id``). Every handler is
  registered behind ``filters.User(user_id=...)`` *and* re-checks the sender itself. Updates from
  anyone else are logged and never answered.
* The bot token comes from ``core.credentials.get_secret("TELEGRAM_BOT_TOKEN")`` and is never logged.
* Messages are sent with ``parse_mode=None`` (plain text) so page-derived text cannot inject markup.

Callback data (<= 64 bytes)
---------------------------
  qa:<qid>:<option index>     answer a question with one of its options
  qs:<qid>:once|always        scope for a pending answer
  ap:<approval id>:1|0        approve / reject a review

In-progress scope choices live in the ``kv`` table (``tg:scope:<qid>``) so they survive restarts.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections import deque
from typing import Any, Awaitable, Callable

from core.config import Settings
from core.credentials import TELEGRAM_TOKEN, get_secret
from core.models import JobStatus, QuestionCategory
from services.database import Database, start_of_day

log = logging.getLogger(__name__)

TELEGRAM_LIMIT = 4096
CHUNK_LIMIT = 4000  # headroom under Telegram's 4096-char limit
MAX_OPTION_BUTTONS = 24
MAX_BUTTON_LABEL = 60
MAX_FIELD_VALUE = 300
SEND_MIN_INTERVAL_S = 1.1  # Telegram allows ~1 message/second per chat
SCOPE_KEY = "tg:scope:{qid}"

HELP_TEXT = (
    "Commands\n"
    "/status – queue counts, pending items, paused state\n"
    "/queue – next 10 queued jobs\n"
    "/pause, /resume – stop/start applying\n"
    "/skip <job_id> – skip a job\n"
    "/retry <job_id> – reset attempts and queue a job again\n"
    "/answer <question_id> <text> – answer a question\n"
    "/approve <id>, /reject <id> – decide a review\n"
    "/help – this message\n\n"
    "You can also answer a question by replying to its message."
)

OnChange = Callable[[], Any] | None


# ----------------------------------------------------------------------------- helpers
def truncate(text: Any, limit: int) -> str:
    s = "" if text is None else str(text)
    s = s.replace("\r", "")
    return s if len(s) <= limit else s[: max(limit - 1, 0)] + "…"


def split_message(text: str, limit: int = CHUNK_LIMIT) -> list[str]:
    """Split on line boundaries into chunks of at most ``limit`` characters."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single overlong line: hard split
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [c for c in chunks if c] or [""]


def _keyboard(rows: list[list[tuple[str, str]]]) -> Any:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    return InlineKeyboardMarkup([[InlineKeyboardButton(text, callback_data=data) for text, data in row] for row in rows])


def _options(q: Any) -> list[str]:
    try:
        opts = json.loads(q["options"] or "[]")
    except (TypeError, ValueError):
        return []
    return [str(o) for o in opts if str(o).strip()]


def _match_option(text: str, options: list[str]) -> str | None:
    t = text.strip().lower()
    for o in options:
        if o.strip().lower() == t:
            return o
    hits = [o for o in options if t and t in o.lower()]
    return hits[0] if len(hits) == 1 else None


# ----------------------------------------------------------------------------- null notifier
class NullNotifier:
    """Used when Telegram is disabled or not configured: alerts go to the console log."""

    def __init__(self, reason: str = "telegram disabled"):
        self.reason = reason

    async def notify(self, text: str) -> None:
        log.info("[notify] %s", text)

    async def flush_pending(self) -> None:
        return None

    async def start(self) -> None:
        log.info("Telegram notifications off (%s); alerts will be logged to the console.", self.reason)

    async def stop(self) -> None:
        return None


# ----------------------------------------------------------------------------- telegram service
class TelegramService:
    def __init__(self, settings: Settings, db: Database, router: Any = None, on_change: OnChange = None, *,
                 bot: Any = None, token: str | None = None):
        if not settings.telegram.authorized_user_id:
            raise ValueError("telegram.authorized_user_id is 0: refusing to start an unauthenticated bot")
        self.settings = settings
        self.db = db
        self.router = router
        self.on_change = on_change
        self.user_id = int(settings.telegram.authorized_user_id)
        self.chat_id = self.user_id  # private chat id == user id
        self._token = token
        self._bot = bot  # injected in tests; otherwise set by start()
        self._app: Any = None
        self._send_lock = asyncio.Lock()
        self._last_send = 0.0
        self._outbox: deque[str] = deque(maxlen=50)
        self.min_interval_s = SEND_MIN_INTERVAL_S

    # ----- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        from telegram import Update
        from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, TypeHandler, filters

        token = self._token or get_secret(TELEGRAM_TOKEN)
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
        app = Application.builder().token(token).build()
        me = filters.User(user_id=self.user_id)

        # Group -1 runs first: drop (and log) everything not from the authorized user.
        app.add_handler(TypeHandler(Update, self._reject_unauthorized), group=-1)
        commands = {
            "start": self.cmd_help, "help": self.cmd_help, "status": self.cmd_status, "pause": self.cmd_pause,
            "resume": self.cmd_resume, "queue": self.cmd_queue, "skip": self.cmd_skip, "retry": self.cmd_retry, "answer": self.cmd_answer,
            "approve": self.cmd_approve, "reject": self.cmd_reject,
        }
        for name, cb in commands.items():
            app.add_handler(CommandHandler(name, cb, filters=me))
        app.add_handler(CallbackQueryHandler(self.on_callback, pattern=r"^(qa|qs|ap):"))
        app.add_handler(MessageHandler(me & filters.TEXT & ~filters.COMMAND, self.on_text))
        app.add_error_handler(self._on_error)

        await app.initialize()
        await app.start()
        await app.updater.start_polling(drop_pending_updates=False)
        self._app = app
        self._bot = app.bot
        log.info("Telegram bot started (authorized user id %s)", self.user_id)

    async def stop(self) -> None:
        app, self._app = self._app, None
        if app is None:
            return
        for step in (app.updater.stop, app.stop, app.shutdown):
            try:
                await step()
            except Exception as e:  # noqa: BLE001
                log.warning("telegram shutdown step failed: %s", type(e).__name__)

    async def _on_error(self, update: object, context: Any) -> None:
        log.warning("telegram handler error: %r", getattr(context, "error", None))

    # ----- security ---------------------------------------------------------
    def _authorized(self, update: Any) -> bool:
        user = getattr(update, "effective_user", None)
        uid = getattr(user, "id", None)
        if uid == self.user_id:
            return True
        log.warning("Ignoring Telegram update from unauthorized user id %s", uid)
        try:
            self.db.log_event(None, "telegram_unauthorized", f"ignored update from user id {uid}")
        except Exception:  # noqa: BLE001
            pass
        return False

    async def _reject_unauthorized(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            from telegram.ext import ApplicationHandlerStop

            raise ApplicationHandlerStop

    # ----- sending ----------------------------------------------------------
    async def _send(self, text: str, reply_markup: Any = None) -> int | None:
        """Send one message (<= CHUNK_LIMIT). Returns the message id, or None on failure (never raises)."""
        if self._bot is None:
            log.info("[telegram not started] %s", truncate(text, 200))
            return None
        async with self._send_lock:
            wait = self._last_send + self.min_interval_s - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                msg = await self._bot.send_message(chat_id=self.chat_id, text=truncate(text, TELEGRAM_LIMIT),
                                                   reply_markup=reply_markup, parse_mode=None)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - network/API errors must never crash the agent
                log.warning("Telegram send failed (%s); will retry later", type(e).__name__)
                return None
            finally:
                self._last_send = time.monotonic()
        return getattr(msg, "message_id", None)

    async def _send_long(self, text: str, reply_markup: Any = None) -> int | None:
        """Split into chunks; buttons go on the last chunk. Returns the last message id or None."""
        chunks = split_message(text)
        mid = None
        for i, chunk in enumerate(chunks):
            mid = await self._send(chunk, reply_markup if i == len(chunks) - 1 else None)
            if mid is None:
                return None
        return mid

    async def notify(self, text: str) -> None:
        if await self._send_long(text) is None:
            self._outbox.append(text)

    async def flush_pending(self) -> None:
        while self._outbox:
            text = self._outbox[0]
            if await self._send_long(text) is None:
                break
            self._outbox.popleft()
        for q in self.db.unsent_questions():
            await self.send_question(q)
        for a in self.db.unsent_approvals():
            await self.send_approval(a)

    async def _changed(self) -> None:
        if self.on_change is None:
            return
        try:
            res = self.on_change()
            if inspect.isawaitable(res):
                await res
        except Exception as e:  # noqa: BLE001
            log.warning("on_change callback failed: %s", e)

    # ----- questions ----------------------------------------------------------
    def _job_label(self, job_id: int) -> str:
        job = self.db.get_job(job_id)
        if job is None:
            return f"job #{job_id}"
        return f"{job.company or '?'} – {job.title or '?'} (job #{job.id})"

    def question_text(self, q: Any) -> str:
        opts = _options(q)
        meta = q["category"] or "question"
        if q["reason"]:
            meta += f"/{q['reason']}"
        lines = [f"❓ {self._job_label(q['job_id'])}", truncate(q["label"], 1500), f"({truncate(meta, 300)})"]
        if q["suggestion"]:
            lines.append(f"Suggestion: {truncate(q['suggestion'], 800)}")
        if opts and len(opts) > MAX_OPTION_BUTTONS:
            lines.append("Options: " + truncate("; ".join(opts), 1500))
            lines.append("Reply to this message with the exact option text.")
        elif not opts:
            lines.append(f"Reply to this message with your answer, or /answer {q['id']} <text>")
        lines.append(f"[question {q['id']}]")
        return "\n".join(lines)

    async def send_question(self, q: Any) -> int | None:
        opts = _options(q)
        markup = None
        if opts and len(opts) <= MAX_OPTION_BUTTONS:
            markup = _keyboard([[(truncate(o, MAX_BUTTON_LABEL), f"qa:{q['id']}:{i}")] for i, o in enumerate(opts)])
        mid = await self._send_long(self.question_text(q), markup)
        if mid is not None:
            self.db.execute("UPDATE questions SET telegram_message_id=? WHERE id=?", (mid, q["id"]))
        return mid

    async def _ask_scope(self, qid: int, answer: str) -> None:
        q = self.db.get_question(qid)
        if q is None or q["status"] != "pending":
            await self._send(f"Question {qid} is no longer pending.")
            return
        self.db.kv_set(SCOPE_KEY.format(qid=qid), json.dumps({"answer": answer, "ts": time.time()}))
        legal = q["category"] == str(QuestionCategory.LEGAL)
        if legal:
            text = (f"Answer for question {qid}: {truncate(answer, 500)}\n"
                    "This is a legal certification: it applies to this application only and will not be saved.")
            rows = [[("This application only", f"qs:{qid}:once")]]
        else:
            text = f"Answer for question {qid}: {truncate(answer, 500)}\nUse it for:"
            rows = [[("This application only", f"qs:{qid}:once"), ("Save permanently", f"qs:{qid}:always")]]
        await self._send(text, _keyboard(rows))

    async def _apply_scope(self, qid: int, scope: str) -> str:
        key = SCOPE_KEY.format(qid=qid)
        raw = self.db.kv_get(key)
        q = self.db.get_question(qid)
        if q is None:
            self.db.kv_delete(key)
            return f"Question {qid} not found."
        if q["status"] != "pending":
            self.db.kv_delete(key)
            return f"Question {qid} was already answered."
        if not raw:
            return f"No pending answer for question {qid}; please answer it again."
        answer = json.loads(raw)["answer"]
        if q["category"] == str(QuestionCategory.LEGAL):
            scope = "once"
        if scope not in ("once", "always"):
            return "Unknown scope."
        self.router.save_user_answer(qid, answer, scope)
        self.db.kv_delete(key)
        msg = f"✅ Saved answer for question {qid} " + ("permanently." if scope == "always" else "for this application only.")
        from services.orchestrator import requeue_if_answered  # lazy: avoids an import cycle

        if requeue_if_answered(self.db, q["job_id"]):
            msg += f"\nAll questions answered – job #{q['job_id']} is queued again."
            await self._changed()
        return msg

    async def _receive_answer(self, qid: int, text: str) -> None:
        q = self.db.get_question(qid)
        if q is None or q["status"] != "pending":
            await self._send(f"Question {qid} is not pending.")
            return
        opts = _options(q)
        answer = text.strip()
        if opts:
            matched = _match_option(answer, opts)
            if matched is None:
                await self._send(f"'{truncate(answer, 100)}' is not one of the options for question {qid}.")
                return
            answer = matched
        if not answer:
            await self._send("Empty answer ignored.")
            return
        await self._ask_scope(qid, answer)

    # ----- approvals ----------------------------------------------------------
    def approval_text(self, a: Any) -> str:
        try:
            payload = json.loads(a["payload"])
        except (TypeError, ValueError):
            payload = {}
        job = payload.get("job") or {}
        lines = [f"📝 Review #{a['id']}: {job.get('company') or '?'} – {job.get('title') or '?'} (job #{a['job_id']})"]
        if job.get("url"):
            lines.append(truncate(job["url"], 300))
        lines.append("")
        for f in payload.get("fields") or []:
            label = truncate(f.get("label") or "?", 120)
            value = truncate(f.get("value"), MAX_FIELD_VALUE).replace("\n", " ")
            src = f.get("source")
            lines.append(f"• {label}: {value}" + (f" [{src}]" if src else ""))
        lines.append("")
        lines.append(f"/approve {a['id']} or /reject {a['id']}")
        return "\n".join(lines)

    async def send_approval(self, a: Any) -> int | None:
        markup = _keyboard([[("✅ Approve", f"ap:{a['id']}:1"), ("❌ Reject", f"ap:{a['id']}:0")]])
        mid = await self._send_long(self.approval_text(a), markup)
        if mid is not None:
            self.db.execute("UPDATE approvals SET telegram_message_id=? WHERE id=?", (mid, a["id"]))
        return mid

    async def _decide(self, approval_id: int, approved: bool) -> str:
        row = self.db.decide_approval(approval_id, approved)
        if row is None:
            return f"Review {approval_id} is not pending (already decided or superseded)."
        await self._changed()
        return f"{'✅ Approved' if approved else '❌ Rejected'} review {approval_id} (job #{row['job_id']})."

    # ----- update handlers ---------------------------------------------------------
    async def on_callback(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        query = update.callback_query
        data = (getattr(query, "data", None) or "").split(":")
        try:
            await query.answer()
        except Exception:  # noqa: BLE001
            pass
        result: str | None = None
        try:
            kind, a, b = data[0], int(data[1]), data[2]
        except (IndexError, ValueError):
            return
        if kind == "qa":
            q = self.db.get_question(a)
            opts = _options(q) if q is not None else []
            if q is None or q["status"] != "pending":
                result = f"Question {a} is no longer pending."
            elif not b.isdigit() or int(b) >= len(opts):
                result = "Unknown option."
            else:
                await self._ask_scope(a, opts[int(b)])
                await self._edit(query, f"{self.question_text(q)}\n→ {truncate(opts[int(b)], 200)}")
                return
        elif kind == "qs":
            result = await self._apply_scope(a, b)
        elif kind == "ap" and b in ("0", "1"):
            result = await self._decide(a, b == "1")
        if result:
            await self._edit(query, result)

    async def _edit(self, query: Any, text: str) -> None:
        try:
            await query.edit_message_text(truncate(text, TELEGRAM_LIMIT))
        except Exception as e:  # noqa: BLE001
            log.debug("edit_message_text failed: %s", type(e).__name__)
            await self._send(truncate(text, CHUNK_LIMIT))

    async def on_text(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        msg = update.effective_message
        reply_to = getattr(msg, "reply_to_message", None)
        if reply_to is None:
            await self._send("To answer a question, reply to its message or use /answer <id> <text>. /help for commands.")
            return
        row = self.db.query_one("SELECT id FROM questions WHERE telegram_message_id=? AND status='pending'",
                                (reply_to.message_id,))
        if row is None:
            await self._send("That message is not a pending question.")
            return
        await self._receive_answer(row["id"], msg.text or "")

    @staticmethod
    def _args(context: Any) -> list[str]:
        return list(getattr(context, "args", None) or [])

    async def cmd_help(self, update: Any, context: Any) -> None:
        if self._authorized(update):
            await self._send(HELP_TEXT)

    async def cmd_status(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        counts = self.db.status_counts()
        pending_q = len(self.db.pending_questions())
        row = self.db.query_one("SELECT COUNT(*) n FROM approvals WHERE status='pending'")
        pending_a = int(row["n"]) if row else 0
        runs = self.db.runs_since(start_of_day())
        found = self.db.query_one("SELECT COUNT(*) n FROM jobs WHERE created_at >= ?", (start_of_day(),))
        lines = [
            "⏸ Paused" if self.db.is_paused() else "▶️ Running",
            "Jobs: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"),
            f"Pending questions: {pending_q} · pending reviews: {pending_a}",
            f"Today: {int(found['n']) if found else 0} discovered, {len(runs)} runs, "
            f"{self.db.submitted_today()} submitted/dry-run",
            f"Mode: {'dry-run' if self.settings.dry_run else 'live'}, approval {self.settings.approval.mode}",
        ]
        await self._send("\n".join(lines))

    async def cmd_pause(self, update: Any, context: Any) -> None:
        if self._authorized(update):
            self.db.set_paused(True)
            await self._changed()
            await self._send("⏸ Paused. /resume to continue.")

    async def cmd_resume(self, update: Any, context: Any) -> None:
        if self._authorized(update):
            self.db.set_paused(False)
            await self._changed()
            await self._send("▶️ Resumed.")

    async def cmd_queue(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        rows = self.db.query("SELECT id, company, title FROM jobs WHERE status='queued' "
                             "ORDER BY priority DESC, created_at ASC LIMIT 10")
        if not rows:
            await self._send("Queue is empty.")
            return
        await self._send("Next up:\n" + "\n".join(f"#{r['id']} {truncate(r['company'] or '?', 60)} – "
                                                  f"{truncate(r['title'] or '?', 100)}" for r in rows))

    async def cmd_skip(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        args = self._args(context)
        if not args or not args[0].lstrip("#").isdigit():
            await self._send("Usage: /skip <job_id>")
            return
        job_id = int(args[0].lstrip("#"))
        job = self.db.get_job(job_id)
        if job is None:
            await self._send(f"Job #{job_id} not found.")
            return
        self.db.set_status(job_id, JobStatus.SKIPPED, "skipped via Telegram")
        await self._changed()
        await self._send(f"Skipped job #{job_id}.")

    async def cmd_retry(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        args = self._args(context)
        if not args or not args[0].lstrip("#").isdigit():
            await self._send("Usage: /retry <job_id>")
            return
        job_id = int(args[0].lstrip("#"))
        if self.db.get_job(job_id) is None:
            await self._send(f"Job #{job_id} not found.")
            return
        self.db.update_job(job_id, attempts=0)
        self.db.set_status(job_id, JobStatus.QUEUED, "manual retry", next_attempt_at=0)
        await self._changed()
        await self._send(f"Job #{job_id} queued for retry.")

    async def cmd_answer(self, update: Any, context: Any) -> None:
        if not self._authorized(update):
            return
        args = self._args(context)
        if len(args) < 2 or not args[0].isdigit():
            await self._send("Usage: /answer <question_id> <text>")
            return
        await self._receive_answer(int(args[0]), " ".join(args[1:]))

    async def _cmd_decide(self, update: Any, context: Any, approved: bool) -> None:
        if not self._authorized(update):
            return
        args = self._args(context)
        if not args or not args[0].isdigit():
            await self._send(f"Usage: /{'approve' if approved else 'reject'} <id>")
            return
        await self._send(await self._decide(int(args[0]), approved))

    async def cmd_approve(self, update: Any, context: Any) -> None:
        await self._cmd_decide(update, context, True)

    async def cmd_reject(self, update: Any, context: Any) -> None:
        await self._cmd_decide(update, context, False)


# ----------------------------------------------------------------------------- factories
def build_notifier(settings: Settings, db: Database, router: Any = None,
                   on_change: Callable[[], Any | Awaitable[Any]] | None = None) -> TelegramService | NullNotifier:
    """TelegramService when enabled and configured, otherwise a console NullNotifier."""
    if not settings.telegram.enabled:
        return NullNotifier("disabled in config")
    if not settings.telegram.authorized_user_id:
        log.warning("telegram.authorized_user_id is 0; Telegram stays off until it is configured")
        return NullNotifier("authorized_user_id not set")
    if not get_secret(TELEGRAM_TOKEN):
        return NullNotifier("TELEGRAM_BOT_TOKEN missing")
    return TelegramService(settings, db, router, on_change)


async def send_test_message(settings: Settings) -> bool:
    """Send a one-off test message to the authorized user. Returns True on success."""
    token = get_secret(TELEGRAM_TOKEN)
    if not token or not settings.telegram.authorized_user_id:
        return False
    try:
        from telegram import Bot

        async with Bot(token) as bot:
            await bot.send_message(chat_id=settings.telegram.authorized_user_id,
                                   text="✅ Internship agent: Telegram is connected.", parse_mode=None)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Telegram test message failed: %s", type(e).__name__)
        return False


create_notifier = build_notifier  # alias
