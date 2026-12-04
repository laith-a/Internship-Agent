"""Internship application agent: command-line interface and main loop.

    uv run main.py setup            interactive first-run setup
    uv run main.py start            run the agent (dry-run unless --live)
    uv run main.py status           queue overview
    uv run main.py --help           all commands
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")  # browser-use telemetry off
os.environ.setdefault("BROWSER_USE_NO_UPDATE_CHECK", "1")
os.environ.setdefault("BROWSER_USE_SETUP_LOGGING", "false")

import typer
from rich.console import Console
from rich.table import Table

from core.config import DEFAULT_PROFILE_PATH, DEFAULT_SETTINGS_PATH, Settings, load_settings
from core.credentials import env_file_permissions_ok
from core.models import JobStatus
from core.profile import load_profile
from core.roles import classify_role
from core.urls import canonicalize, dedupe_key, detect_ats, external_id, is_http_url
from services.database import Database, fmt_ts

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Local-first internship application agent.")
answers_app = typer.Typer(help="Manage the permanent answer bank (data/answer_bank.json).")
app.add_typer(answers_app, name="answers")
console = Console()


# ---------------------------------------------------------------------- plumbing
def _setup_logging(settings: Settings, verbose: bool = False) -> None:
    settings.ensure_dirs()
    handlers: list[logging.Handler] = [logging.FileHandler(settings.logs_path / "agent.log")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers, force=True)
    for noisy in ("httpx", "httpcore", "telegram", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _ctx() -> tuple[Settings, Database]:
    settings = load_settings()
    settings.ensure_dirs()
    env = Path(DEFAULT_SETTINGS_PATH).parent / ".env"
    if not env_file_permissions_ok(env):
        console.print("[yellow]warning:[/] .env is readable by other users; run `chmod 600 .env`")
    return settings, Database(settings.db_path)


def _job_or_exit(db: Database, job_id: int):
    job = db.get_job(job_id)
    if job is None:
        console.print(f"[red]No job #{job_id}[/]")
        raise typer.Exit(1)
    return job


def build_components(settings: Settings, db: Database, profile):
    """Local model, Codex and notifier, each optional and failure-tolerant."""
    local = codex = None
    if settings.local_llm.enabled:
        try:
            from agents.local_llm import build_local_model

            local = build_local_model(settings, db)
        except Exception as e:  # missing backend should not stop deterministic automation
            logging.getLogger(__name__).warning("local model unavailable: %s", e)
    try:
        from agents.cloud import build_cloud_writer

        codex = build_cloud_writer(settings, db, profile)  # Codex and/or Claude Code, in cloud.order
    except Exception as e:
        logging.getLogger(__name__).warning("cloud writers unavailable: %s", e)
    return local, codex


def build_sources(settings: Settings, db: Database, local) -> list:
    sources = []
    if settings.sources.jobright_github.enabled:
        from services.jobright import JobrightSource

        sources.append(JobrightSource(settings, db))
    if settings.sources.watcher.enabled and settings.sources.watcher.companies:
        from services.watcher import CompanyWatcher

        sources.append(CompanyWatcher(settings, db, local_model=local if settings.sources.watcher.use_local_llm else None))
    return sources


# ---------------------------------------------------------------------- commands
@app.command()
def setup() -> None:
    """Interactive first-run setup (profile, credentials, prerequisites)."""
    from services.setup_wizard import run_setup

    run_setup(DEFAULT_SETTINGS_PATH, DEFAULT_PROFILE_PATH)


@app.command()
def start(
    live: bool = typer.Option(False, "--live", help="Allow real submissions (still requires approval unless configured)."),
    once: bool = typer.Option(False, "--once", help="Process the runnable queue once, then exit."),
    no_sources: bool = typer.Option(False, "--no-sources", help="Do not poll Jobright/watchers."),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """Start the agent. Dry-run (never submits) unless --live is given and confirmed."""
    settings, db = _ctx()
    if live:
        if settings.dry_run and os.environ.get("IA_DRY_RUN") is None:
            console.print("config.yaml has dry_run: true. [bold]--live[/] overrides it for this run.")
        typed = typer.prompt("Type LIVE to allow real submissions")
        if typed.strip() != "LIVE":
            console.print("Not confirmed; staying in dry-run.")
        else:
            settings.dry_run = False
    else:
        settings.dry_run = True
    _setup_logging(settings, verbose)
    profile = load_profile(settings)
    local, codex = build_components(settings, db, profile)

    from services.orchestrator import AlreadyRunning, InstanceLock, Orchestrator

    async def _main() -> None:
        notifier = None
        try:
            from services.telegram import build_notifier

            notifier = build_notifier(settings, db, None)
        except Exception as e:
            logging.getLogger(__name__).warning("telegram unavailable: %s", e)
        sources = [] if no_sources else build_sources(settings, db, local)
        orch = Orchestrator(settings, db, profile, local=local, codex=codex, notifier=notifier, sources=sources)
        if notifier is not None and hasattr(notifier, "router"):
            notifier.router = orch.router  # answers saved through the same router/bank
            notifier.on_change = orch.wake
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, orch.stop)
        if notifier is not None and hasattr(notifier, "start"):
            await notifier.start()
        try:
            if local is not None and hasattr(local, "start"):
                await local.start()
            await orch.run(once=once)
        finally:
            if notifier is not None and hasattr(notifier, "stop"):
                await notifier.stop()
            if local is not None and hasattr(local, "stop"):
                await local.stop()

    mode = "DRY-RUN (no submissions)" if settings.dry_run else f"LIVE (approval: {settings.approval.mode})"
    console.print(f"[bold]Internship agent[/] — {mode}. Ctrl-C to stop. Logs: {settings.logs_path / 'agent.log'}")
    try:
        with InstanceLock(settings.data_path / "agent.lock"):
            asyncio.run(_main())
    except AlreadyRunning as e:
        console.print(f"[red]{e}[/]. Use `pause`/`resume`/`status` to control it.")
        raise typer.Exit(1)


@app.command()
def pause() -> None:
    """Pause processing (the running agent finishes the current step and waits)."""
    _, db = _ctx()
    db.set_paused(True)
    console.print("Paused.")


@app.command()
def resume() -> None:
    """Resume processing."""
    _, db = _ctx()
    db.set_paused(False)
    console.print("Resumed.")


@app.command()
def status() -> None:
    """Queue overview, pending questions/approvals and today's usage."""
    settings, db = _ctx()
    counts = db.status_counts()
    t = Table(title="Applications", show_header=True)
    t.add_column("status")
    t.add_column("count", justify="right")
    for s in JobStatus:
        if counts.get(str(s)):
            t.add_row(str(s), str(counts[str(s)]))
    console.print(t)
    from services.database import start_of_day

    console.print(f"Paused: {db.is_paused()}   Dry-run (config): {settings.dry_run}   Approval: {settings.approval.mode}")
    pending_approvals = len(db.query("SELECT id FROM approvals WHERE status='pending'"))
    console.print(f"Pending questions: {len(db.pending_questions())}   Pending approvals: {pending_approvals}")
    console.print(f"Today: submitted/dry-run {db.submitted_today()}/{settings.targeting.max_applications_per_day}   "
                  f"local LLM calls {db.usage_count('mlx', start_of_day()) + db.usage_count('ollama', start_of_day())}   "
                  f"Codex {db.usage_count('codex', start_of_day())}/{settings.codex.daily_call_limit}   "
                  f"Claude Code {db.usage_count('claude_code', start_of_day())}/{settings.claude_code.daily_call_limit}")
    for key, name in (("codex_disabled_until", "Codex"), ("claude_code_disabled_until", "Claude Code")):
        until = db.kv_get(key)
        if until and float(until) > __import__("time").time():
            console.print(f"[yellow]{name} paused until {fmt_ts(float(until))} (usage limit)[/]")


@app.command()
def queue(status_filter: Optional[str] = typer.Option(None, "--status", "-s"), limit: int = 30) -> None:
    """List jobs (most recently updated first)."""
    _, db = _ctx()
    t = Table(show_header=True)
    for col in ("id", "status", "company", "title", "role", "ats", "attempts", "updated", "note"):
        t.add_column(col)
    for j in db.list_jobs(status_filter, limit):
        t.add_row(str(j.id), j.status, (j.company or "")[:22], (j.title or "")[:40], j.role_type or "", j.ats or "",
                  str(j.attempts), fmt_ts(j.updated_at), (j.last_error or "")[:40])
    console.print(t)


@app.command()
def history(job_id: int) -> None:
    """Full event history for one job."""
    _, db = _ctx()
    job = _job_or_exit(db, job_id)
    console.print(f"[bold]{job.label}[/]  {job.status}\n{job.url}" + (f"\napply: {job.apply_url}" if job.apply_url else ""))
    for e in db.events_for(job_id):
        console.print(f"  {fmt_ts(e['ts'])}  [cyan]{e['kind']}[/]  {e['message'] or ''}")


@app.command()
def add(url: str, company: Optional[str] = None, title: Optional[str] = None,
        role: Optional[str] = typer.Option(None, help="swe or pm (auto-detected from the title otherwise)")) -> None:
    """Add one application URL to the queue."""
    settings, db = _ctx()
    if not is_http_url(url if "://" in url else "https://" + url):
        console.print("[red]Not a valid URL[/]")
        raise typer.Exit(1)
    role_type = role
    if role_type is None and title:
        role_type = classify_role(title, wanted=list(settings.targeting.role_types)).role_type
    job, created = db.add_job(canonical_url=canonicalize(url), url=url, source="manual", company=company, title=title,
                              role_type=role_type, ats=detect_ats(url), external_id=external_id(url),
                              dedupe_key=dedupe_key(company, title))
    console.print(f"{'Added' if created else 'Already queued'}: #{job.id} ({job.status})")


@app.command(name="import")
def import_file(path: Path) -> None:
    """Import URLs from a text file (one per line) or CSV (url,company,title)."""
    _, db = _ctx()
    from services.jobright import import_urls

    result = import_urls(db, path.read_text().splitlines(), source="manual")
    console.print(result)


@app.command()
def questions() -> None:
    """Questions waiting for your answer."""
    _, db = _ctx()
    rows = db.pending_questions()
    if not rows:
        console.print("No pending questions.")
    for q in rows:
        job = db.get_job(q["job_id"])
        opts = json.loads(q["options"] or "[]")
        console.print(f"[bold]Q{q['id']}[/] {job.label if job else ''} [{q['category']}]\n   {q['label']}"
                      + (f"\n   options: {' | '.join(opts)}" if opts else "") + (f"\n   ({q['reason']})" if q["reason"] else ""))


@app.command()
def answer(qid: int, text: str, always: bool = typer.Option(False, "--always", help="Save permanently in the answer bank.")) -> None:
    """Answer a pending question (for this application only, unless --always)."""
    settings, db = _ctx()
    from agents.router import Router
    from services.answer_bank import AnswerBank
    from services.orchestrator import requeue_if_answered

    profile = load_profile(settings)
    router = Router(settings, db, profile, AnswerBank(settings.answer_bank_path))
    q = db.get_question(qid)
    if q is None:
        console.print(f"[red]No question {qid}[/]")
        raise typer.Exit(1)
    router.save_user_answer(qid, text, "always" if always else "once")
    requeued = requeue_if_answered(db, q["job_id"])
    console.print("Saved" + (" permanently" if always and q["category"] != "legal" else " for this application")
                  + ("; job requeued." if requeued else "."))


@app.command()
def approve(job_id: int) -> None:
    """Approve the pending submission for a job."""
    _, db = _ctx()
    row = db.query_one("SELECT id FROM approvals WHERE job_id=? AND status='pending' ORDER BY id DESC LIMIT 1", (job_id,))
    if not row:
        console.print("No pending approval for that job.")
        raise typer.Exit(1)
    db.decide_approval(row["id"], True)
    console.print("Approved; it will be submitted on the next run (only when started with --live).")


@app.command()
def reject(job_id: int) -> None:
    """Reject the pending submission for a job."""
    _, db = _ctx()
    row = db.query_one("SELECT id FROM approvals WHERE job_id=? AND status='pending' ORDER BY id DESC LIMIT 1", (job_id,))
    if not row:
        console.print("No pending approval for that job.")
        raise typer.Exit(1)
    db.decide_approval(row["id"], False)
    console.print("Rejected.")


@app.command()
def review(job_id: int) -> None:
    """Show the answers awaiting approval for a job."""
    _, db = _ctx()
    row = db.latest_approval(job_id)
    if not row:
        console.print("No approval request for that job.")
        raise typer.Exit(1)
    payload = json.loads(row["payload"])
    console.print(f"[bold]{payload['job'].get('company')} – {payload['job'].get('title')}[/] ({row['status']})")
    for f in payload["fields"]:
        console.print(f"  [cyan]{f['label'][:70]}[/]: {f['value']}  [dim]({f['source']})[/]")


@app.command()
def retry(job_id: int) -> None:
    """Requeue a job (e.g. after you completed a login or MFA)."""
    _, db = _ctx()
    job = _job_or_exit(db, job_id)
    db.update_job(job_id, attempts=0)
    db.set_status(job_id, JobStatus.QUEUED, f"manual retry (was {job.status})", next_attempt_at=0)
    console.print(f"Requeued #{job_id}.")


@app.command()
def skip(job_id: int) -> None:
    """Skip a job."""
    _, db = _ctx()
    _job_or_exit(db, job_id)
    db.set_status(job_id, JobStatus.SKIPPED, "skipped by you")
    console.print(f"Skipped #{job_id}.")


@answers_app.command("list")
def answers_list() -> None:
    settings, _ = _ctx()
    from services.answer_bank import AnswerBank

    bank = AnswerBank(settings.answer_bank_path)
    for i, e in enumerate(bank.entries):
        console.print(f"[bold]{i}[/] {e.question[:80]}\n    → {e.answer[:120]}  [dim]({e.source}, used {e.uses}x)[/]")
    if not bank.entries:
        console.print("Answer bank is empty.")


@answers_app.command("delete")
def answers_delete(index: int) -> None:
    settings, _ = _ctx()
    from services.answer_bank import AnswerBank

    console.print("Deleted." if AnswerBank(settings.answer_bank_path).delete(index) else "No such entry.")


@app.command()
def summary(date: Optional[str] = typer.Option(None, help="YYYY-MM-DD (default today)")) -> None:
    """Daily summary."""
    _, db = _ctx()
    from services.summary import daily_summary, format_summary

    console.print(format_summary(daily_summary(db, date, codex_daily_limit=load_settings().codex.daily_call_limit)))


@app.command()
def stats(days: int = 7) -> None:
    """Metrics: completion rate, time per application, local vs Codex usage."""
    _, db = _ctx()
    settings = load_settings()
    from services.summary import format_stats, stats as compute_stats

    console.print(format_stats(compute_stats(db, days, codex_daily_limit=settings.codex.daily_call_limit)))


@app.command()
def login(url: str) -> None:
    """Open the persistent browser so you can sign in once (sessions are reused afterwards)."""
    settings, _ = _ctx()
    settings.browser.headless = False
    settings.browser.block_resource_types = []

    async def _run() -> None:
        from agents.browser import BrowserManager

        mgr = BrowserManager(settings)
        page = await mgr.new_page()
        await page.goto(url if "://" in url else "https://" + url)
        console.print("Sign in in the browser window, then press Enter here to save the session.")
        await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)
        await mgr.close()

    asyncio.run(_run())
    console.print("Session saved in the persistent browser profile.")


@app.command(name="poll-sources")
def poll_sources() -> None:
    """Fetch Jobright lists and watched company boards once."""
    settings, db = _ctx()
    _setup_logging(settings)
    profile = load_profile(settings)
    local, _ = build_components(settings, db, profile)

    async def _run() -> int:
        from services.orchestrator import Orchestrator

        orch = Orchestrator(settings, db, profile, local=local, sources=build_sources(settings, db, local))
        try:
            if local is not None and hasattr(local, "start") and settings.sources.watcher.use_local_llm and settings.sources.watcher.companies:
                await local.start()
            return await orch.poll_sources_once()
        finally:
            if local is not None and hasattr(local, "stop"):
                await local.stop()

    console.print(f"New jobs: {asyncio.run(_run())}")


@app.command(name="telegram-test")
def telegram_test() -> None:
    """Send a test message to your Telegram account."""
    settings, _ = _ctx()
    from services.telegram import send_test_message

    ok = asyncio.run(send_test_message(settings))
    console.print("Sent." if ok else "[red]Failed[/] (check TELEGRAM_BOT_TOKEN and TELEGRAM_AUTHORIZED_USER_ID in .env)")


class _NoPrompt:
    """Non-interactive prompter for `doctor`: never installs anything, never asks."""

    def ask(self, key, prompt, default=None, *, password=False, choices=None):
        return default

    def confirm(self, key, prompt, default=True):
        return False

    def ask_int(self, key, prompt, default=None):
        return default


@app.command()
def doctor() -> None:
    """Check prerequisites and configuration (read-only; installs nothing)."""
    settings, db = _ctx()
    profile = load_profile(settings)
    from services.setup_wizard import SystemProbe, check_prerequisites, print_checks

    print_checks(check_prerequisites(settings, _NoPrompt(), SystemProbe(), console), console)
    ok = lambda b: "[green]ok[/]" if b else "[red]missing[/]"  # noqa: E731
    console.print(f"config.yaml           {ok(DEFAULT_SETTINGS_PATH.exists())}")
    console.print(f"preferences.txt       {ok(DEFAULT_PROFILE_PATH.exists())}")
    for rt in ("swe", "pm"):
        console.print(f"resume ({rt})          {ok(profile.resume_path(rt, settings) is not None)}")
    from core.credentials import get_secret

    import shutil as _sh

    for name, cfg in (("codex CLI", settings.codex), ("claude CLI", settings.claude_code)):
        console.print(f"{name:<21} {ok(_sh.which(cfg.binary) is not None)}  enabled={cfg.enabled}")
    console.print(f"cloud order           {settings.cloud.order}")
    console.print(f"telegram token        {ok(bool(get_secret('TELEGRAM_BOT_TOKEN')))}   user id set: {settings.telegram.authorized_user_id != 0}")
    missing = [k for k, v in {"first_name": profile.personal.first_name, "last_name": profile.personal.last_name,
                              "email": profile.personal.email, "phone": profile.personal.phone,
                              "work authorization": profile.work_authorization.authorized_to_work_us,
                              "sponsorship (now)": profile.work_authorization.requires_sponsorship_now}.items() if v is None]
    if missing:
        console.print(f"[yellow]profile fields not set (you'll be asked per application):[/] {', '.join(missing)}")
    if settings.local_llm.enabled:
        try:
            from agents.local_llm import build_local_model

            console.print(f"local model           {asyncio.run(build_local_model(settings, db).health())}")
        except Exception as e:
            console.print(f"local model           [red]{e}[/]")
    console.print(f"dry_run={settings.dry_run} approval={settings.approval.mode} "
                  f"generic_backend={settings.generic_agent.backend}")


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
