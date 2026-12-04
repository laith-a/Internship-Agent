"""Interactive first-run setup: ``uv run main.py setup``.

Safe to re-run: current values are shown as defaults (press Enter to keep), files are only
rewritten after a confirmation, and dry_run is never turned off here.

What it does
  1. Checks prerequisites: Python/uv, Playwright Chromium (offers to install it), the local model
     backend (MLX on Apple Silicon by default, or Ollama), and the Codex CLI login status.
     It prints install commands instead of running them (except the Chromium install, after asking)
     and never makes a Codex model call.
  2. Writes preferences.txt from your answers. Nothing is prefilled with invented values; a skipped
     field stays null, which means "ask me via Telegram when a form needs it".
  3. Writes .env (chmod 600) with the Telegram bot token and your user id.
  4. Checks resumes/swe.pdf, resumes/pm.pdf and resumes/candidate_facts.json.
  5. Creates data/ and logs/ and prints the next steps.

Every interaction goes through a ``Prompter`` and every external probe through ``SystemProbe``,
so tests can drive the whole flow without a terminal, network or subprocesses.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml
from rich.console import Console

from core.config import Settings
from core.profile import Profile

CLEAR = "-"  # typing this clears an existing value back to null (unknown)
YES, NO, SKIP = "yes", "no", "skip"


# --------------------------------------------------------------------------------------------
# Injectable interaction
# --------------------------------------------------------------------------------------------
class Prompter(Protocol):
    def ask(self, key: str, prompt: str, default: str | None = None, *, password: bool = False,
            choices: list[str] | None = None) -> str | None: ...

    def confirm(self, key: str, prompt: str, default: bool = True) -> bool: ...

    def ask_int(self, key: str, prompt: str, default: int | None = None) -> int | None: ...


class RichPrompter:
    """Terminal prompts via rich.prompt. ``key`` is ignored (it exists for tests)."""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def ask(self, key: str, prompt: str, default: str | None = None, *, password: bool = False,
            choices: list[str] | None = None) -> str | None:
        from rich.prompt import Prompt

        kwargs: dict[str, Any] = {"console": self.console, "password": password, "choices": choices}
        if default is not None:
            kwargs["default"] = default
            kwargs["show_default"] = not password
        else:
            kwargs["default"] = ""
            kwargs["show_default"] = False
        value = Prompt.ask(prompt, **kwargs)
        return value if value != "" else default

    def confirm(self, key: str, prompt: str, default: bool = True) -> bool:
        from rich.prompt import Confirm

        return bool(Confirm.ask(prompt, default=default, console=self.console))

    def ask_int(self, key: str, prompt: str, default: int | None = None) -> int | None:
        from rich.prompt import IntPrompt, Prompt

        if default is None:
            raw = Prompt.ask(prompt, default="", show_default=False, console=self.console)
            while raw.strip() and not raw.strip().isdigit():
                self.console.print("[red]Please enter a number (or press Enter to skip).[/red]")
                raw = Prompt.ask(prompt, default="", show_default=False, console=self.console)
            return int(raw) if raw.strip() else None
        return int(IntPrompt.ask(prompt, default=default, console=self.console))


@dataclass
class CmdResult:
    returncode: int
    stdout: str = ""


def _run(cmd: list[str], timeout: float = 30.0) -> CmdResult:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return CmdResult(p.returncode, (p.stdout or "") + (p.stderr or ""))
    except (OSError, subprocess.TimeoutExpired) as e:
        return CmdResult(127, str(e))


def _http_get_json(url: str, timeout: float = 3.0) -> Any | None:
    try:
        import httpx

        r = httpx.get(url, timeout=timeout)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def _mlx_importable() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("mlx_lm") is not None and importlib.util.find_spec("mlx") is not None
    except Exception:
        return False


@dataclass
class SystemProbe:
    """Everything that touches the machine. Replace attributes in tests."""

    which: Callable[[str], str | None] = shutil.which
    run: Callable[..., CmdResult] = _run
    http_get_json: Callable[[str], Any | None] = _http_get_json
    machine: Callable[[], str] = platform.machine
    mlx_importable: Callable[[], bool] = _mlx_importable
    python_version: tuple[int, int] = field(default_factory=lambda: (sys.version_info.major, sys.version_info.minor))
    hf_cache_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))


# --------------------------------------------------------------------------------------------
# Prerequisites
# --------------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""  # exact command(s) to run yourself


CHROMIUM_PROBE = (
    "import os,sys\n"
    "from playwright.sync_api import sync_playwright\n"
    "with sync_playwright() as p:\n"
    "    sys.exit(0 if os.path.exists(p.chromium.executable_path) else 1)\n"
)


def hf_cache_path(model: str, cache_dir: Path) -> Path:
    return cache_dir / ("models--" + model.replace("/", "--"))


def check_prerequisites(settings: Settings, prompter: Prompter, probe: SystemProbe, console: Console) -> list[Check]:
    checks: list[Check] = []

    # Python / uv
    py_ok = probe.python_version >= (3, 12)
    checks.append(Check("Python >= 3.12", py_ok, ".".join(map(str, probe.python_version)),
                        "" if py_ok else "uv python install 3.12 && uv sync"))
    uv = probe.which("uv")
    checks.append(Check("uv", bool(uv), uv or "not found", "" if uv else "brew install uv"))

    # Playwright Chromium
    r = probe.run([sys.executable, "-c", CHROMIUM_PROBE], 60)
    chromium_ok = r.returncode == 0
    if not chromium_ok and uv and prompter.confirm(
            "install_chromium", "Playwright Chromium is not installed. Run `uv run playwright install chromium` now?", True):
        console.print("Installing Chromium (about 150 MB)...")
        inst = probe.run(["uv", "run", "playwright", "install", "chromium"], 900)
        chromium_ok = inst.returncode == 0
    checks.append(Check("Playwright Chromium", chromium_ok, "installed" if chromium_ok else "missing",
                        "" if chromium_ok else "uv run playwright install chromium"))

    # Local model backend
    llm = settings.local_llm
    if not llm.enabled:
        checks.append(Check("Local model", True, "disabled in config.yaml"))
    elif llm.backend == "mlx":
        arm = probe.machine() == "arm64"
        checks.append(Check("Apple Silicon (MLX)", arm, probe.machine(),
                            "" if arm else "MLX needs Apple Silicon; set local_llm.backend: ollama in config.yaml"))
        mlx_ok = probe.mlx_importable()
        checks.append(Check("mlx-lm importable", mlx_ok, "ok" if mlx_ok else "import failed",
                            "" if mlx_ok else "uv sync"))
        model = llm.mlx.model
        cached = hf_cache_path(model, probe.hf_cache_dir).exists()
        checks.append(Check(f"MLX model {model}", cached,
                            "in Hugging Face cache" if cached else "not downloaded yet (downloads on first start)",
                            "" if cached else f"uv run mlx_lm.generate --model {model} --prompt hi --max-tokens 5"))
    else:
        ollama = probe.which("ollama")
        checks.append(Check("Ollama installed", bool(ollama), ollama or "not found",
                            "" if ollama else "brew install ollama"))
        tags = probe.http_get_json(llm.host.rstrip("/") + "/api/tags") if ollama else None
        running = tags is not None
        checks.append(Check("Ollama running", running, llm.host,
                            "" if running or not ollama else "brew services start ollama   (or: ollama serve)"))
        if running:
            names = {m.get("name", "") for m in (tags or {}).get("models", []) if isinstance(m, dict)}
            pulled = llm.model in names or f"{llm.model}:latest" in names
            checks.append(Check(f"Ollama model {llm.model}", pulled, "pulled" if pulled else "not pulled",
                                "" if pulled else f"ollama pull {llm.model}"))

    # Codex CLI (never triggers a model call: only --help and `login status`)
    if settings.codex.enabled:
        codex = probe.which(settings.codex.binary)
        if not codex:
            checks.append(Check("Codex CLI", False, "not found", "brew install codex   (or: npm i -g @openai/codex), then: codex login"))
        else:
            help_out = probe.run([settings.codex.binary, "--help"], 20).stdout
            status = "unknown"
            logged_in: bool | None = None
            if "login" in help_out:
                login_help = probe.run([settings.codex.binary, "login", "--help"], 20).stdout
                if "status" in login_help:
                    st = probe.run([settings.codex.binary, "login", "status"], 20)
                    logged_in = st.returncode == 0
                    status = (st.stdout.strip().splitlines() or [""])[0][:80] or ("logged in" if logged_in else "not logged in")
            checks.append(Check("Codex CLI login", logged_in is not False,
                                status if logged_in is not None else "installed (login status not checkable)",
                                "" if logged_in is not False else "codex login"))
    return checks


def print_checks(checks: list[Check], console: Console) -> None:
    for c in checks:
        mark = "[green]OK[/green]  " if c.ok else "[yellow]TODO[/yellow]"
        console.print(f"  {mark} {c.name}: {c.detail}", highlight=False)
        if c.fix:
            console.print(f"         run: [bold]{c.fix}[/bold]", highlight=False)


# --------------------------------------------------------------------------------------------
# Profile questions
# --------------------------------------------------------------------------------------------
# (dotted path, prompt, kind) where kind is "text" | "bool" | "list"
PROFILE_FIELDS: list[tuple[str, str, str]] = [
    ("personal.first_name", "First name", "text"),
    ("personal.last_name", "Last name", "text"),
    ("personal.preferred_name", "Preferred name", "text"),
    ("personal.pronouns", "Pronouns", "text"),
    ("personal.email", "Email", "text"),
    ("personal.phone", "Phone", "text"),
    ("personal.phone_country_code", "Phone country code (e.g. +1)", "text"),
    ("personal.location.city", "City", "text"),
    ("personal.location.state", "State", "text"),
    ("personal.location.country", "Country", "text"),
    ("personal.location.postal_code", "Postal code", "text"),
    ("personal.location.street_address", "Street address", "text"),
    ("personal.linkedin", "LinkedIn URL", "text"),
    ("personal.github", "GitHub URL", "text"),
    ("personal.portfolio", "Portfolio URL", "text"),
    ("personal.website", "Website URL", "text"),
    ("education.0.school", "School", "text"),
    ("education.0.degree", "Degree (e.g. Bachelor of Science)", "text"),
    ("education.0.major", "Major", "text"),
    ("education.0.minor", "Minor", "text"),
    ("education.0.gpa", "GPA", "text"),
    ("education.0.start_date", "Education start (YYYY-MM)", "text"),
    ("education.0.graduation_date", "Graduation (YYYY-MM)", "text"),
    ("work_authorization.authorized_to_work_us", "Authorized to work in the US?", "bool"),
    ("work_authorization.requires_sponsorship_now", "Require visa sponsorship now?", "bool"),
    ("work_authorization.requires_sponsorship_future", "Require visa sponsorship in the future?", "bool"),
    ("work_authorization.citizenship_status", "Citizenship status (free text)", "text"),
    ("work_authorization.over_18", "18 or older?", "bool"),
    ("preferences.earliest_start_date", "Earliest start date (YYYY-MM-DD)", "text"),
    ("preferences.willing_to_relocate", "Willing to relocate?", "bool"),
    ("preferences.desired_salary", "Desired salary (text)", "text"),
    ("preferences.previously_employed_by", "Companies you have worked for (comma-separated)", "list"),
    ("current_company", "Current company", "text"),
]


def _get(data: dict, path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, list):
            idx = int(part)
            cur = cur[idx] if idx < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def _set(data: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur: Any = data
    for i, part in enumerate(parts[:-1]):
        nxt_is_index = parts[i + 1].isdigit()
        if isinstance(cur, list):
            idx = int(part)
            while len(cur) <= idx:
                cur.append({})
            cur = cur[idx]
        else:
            if cur.get(part) is None:
                cur[part] = [] if nxt_is_index else {}
            cur = cur[part]
    last = parts[-1]
    if isinstance(cur, list):
        idx = int(last)
        while len(cur) <= idx:
            cur.append(None)
        cur[idx] = value
    else:
        cur[last] = value


def _bool_to_choice(v: Any) -> str:
    return YES if v is True else NO if v is False else SKIP


def ask_profile(existing: dict, prompter: Prompter, console: Console) -> dict:
    """Return profile data (a dict valid for Profile). Existing values are the defaults."""
    data = json.loads(json.dumps(existing))  # deep copy
    console.print(
        "\nPress Enter to keep the value in brackets (or leave it unknown). Type "
        f"'{CLEAR}' to clear a value. Unknown values are asked via Telegram when a form needs them.\n"
        "Work authorization answers are never guessed by any model: 'skip' means you are asked each time."
    )
    for path, label, kind in PROFILE_FIELDS:
        current = _get(data, path)
        if kind == "bool":
            choice = prompter.ask(path, label, _bool_to_choice(current), choices=[YES, NO, SKIP])
            value: Any = True if choice == YES else False if choice == NO else None
        elif kind == "list":
            default = ", ".join(current) if current else None
            raw = prompter.ask(path, label, default)
            value = [] if raw in (None, CLEAR) else [x.strip() for x in raw.split(",") if x.strip()]
        else:
            raw = prompter.ask(path, label, None if current is None else str(current))
            value = None if raw in (None, CLEAR) or not str(raw).strip() else str(raw).strip()
        _set(data, path, value)
    # Drop an all-empty education entry rather than storing a row of nulls.
    edu = data.get("education") or []
    data["education"] = [e for e in edu if isinstance(e, dict) and any(v for v in e.values())]
    return data


PREFERENCES_HEADER = """\
# preferences.txt -- your applicant profile (YAML syntax). Written by `uv run main.py setup`;
# safe to edit by hand. See preferences.example.txt for every field with comments.
# null = unknown: the agent asks you via Telegram instead of guessing.
# Work authorization fields are never inferred by any model. EEO answers default to decline.
"""


def write_preferences(path: Path, data: dict) -> Profile:
    profile = Profile.model_validate(data)  # validates before anything is written
    dumped = profile.model_dump(mode="json")
    # Facts that normally come from resumes/candidate_facts.json: omit when empty so the file wins.
    for key in ("skills", "background_facts"):
        if not dumped.get(key):
            dumped.pop(key, None)
    for key in ("swe_summary", "pm_summary"):
        if dumped.get(key) is None:
            dumped.pop(key, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PREFERENCES_HEADER + yaml.safe_dump(dumped, sort_keys=False, allow_unicode=True))
    path.chmod(0o600)
    return profile


# --------------------------------------------------------------------------------------------
# .env
# --------------------------------------------------------------------------------------------
def read_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def write_env(path: Path, updates: dict[str, str | None]) -> None:
    """Update keys in place, keep every other line, append new keys. Always chmod 600."""
    lines = path.read_text().splitlines() if path.exists() else [
        "# Local secrets for internship-agent. Keep private: chmod 600 .env (never commit).",
        "# See .env.example for all supported keys (WORKDAY_*, ICIMS_*, SITE_<DOMAIN>_*).",
    ]
    done: set[str] = set()
    out: list[str] = []
    for line in lines:
        s = line.strip()
        key = s.split("=", 1)[0].strip() if "=" in s and not s.startswith("#") else None
        if key in updates:
            if updates[key] is not None:
                out.append(f"{key}={updates[key]}")
            done.add(key)
        else:
            out.append(line)
    for k, v in updates.items():
        if k not in done and v is not None:
            out.append(f"{k}={v}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(out) + "\n")
    path.chmod(0o600)


def ask_telegram(env: dict[str, str], prompter: Prompter, console: Console) -> dict[str, str | None]:
    console.print(
        "\n[bold]Telegram[/bold] (questions, approvals and alerts on your phone)\n"
        "  1. In Telegram, open @BotFather, send /newbot, pick a name; it replies with a bot token.\n"
        "  2. Open @userinfobot and send any message; it replies with your numeric user id.\n"
        "  3. Open your new bot and press Start so it can message you.\n"
        "Only this one user id is allowed to control the bot."
    )
    updates: dict[str, str | None] = {}
    cur_token = env.get("TELEGRAM_BOT_TOKEN") or None
    hint = " (Enter keeps the saved token)" if cur_token else " (Enter to skip)"
    token = prompter.ask("telegram_token", "Bot token" + hint, None, password=True)
    if token and token.strip() and token.strip() != CLEAR:
        token = token.strip()
        if ":" not in token:
            console.print("[yellow]That does not look like a bot token (expected '<digits>:<letters>'); saved anyway.[/yellow]")
        updates["TELEGRAM_BOT_TOKEN"] = token
    elif token == CLEAR:
        updates["TELEGRAM_BOT_TOKEN"] = ""
    cur_uid = env.get("TELEGRAM_AUTHORIZED_USER_ID", "")
    uid = prompter.ask_int("telegram_user_id", "Your Telegram user id",
                           int(cur_uid) if cur_uid.strip().isdigit() else None)
    if uid is not None:
        updates["TELEGRAM_AUTHORIZED_USER_ID"] = str(uid)
    return updates


# --------------------------------------------------------------------------------------------
# Files and folders
# --------------------------------------------------------------------------------------------
EMPTY_FACTS = {"current_company": None, "skills": [], "swe_summary": None, "pm_summary": None, "background_facts": []}


def _resolve(root: Path, p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else root / path


def check_resumes(resumes_dir: Path, prompter: Prompter, console: Console) -> list[Check]:
    resumes_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    for name, role in (("swe.pdf", "software engineering"), ("pm.pdf", "product management")):
        p = resumes_dir / name
        checks.append(Check(f"resumes/{name}", p.exists(), "found" if p.exists() else "missing",
                            "" if p.exists() else f"copy your {role} resume PDF to {p}"))
    facts = resumes_dir / "candidate_facts.json"
    if not facts.exists() and prompter.confirm(
            "create_facts", "Create an empty resumes/candidate_facts.json to fill in (skills, summaries, facts)?", True):
        facts.write_text(json.dumps(EMPTY_FACTS, indent=2) + "\n")
        facts.chmod(0o600)
    checks.append(Check("resumes/candidate_facts.json", facts.exists(), "found" if facts.exists() else "missing",
                        "fill it with TRUE facts from your resume (see resumes/candidate_facts.example.json)"
                        if facts.exists() else "cp resumes/candidate_facts.example.json resumes/candidate_facts.json, "
                        "then replace every value"))
    return checks


def ensure_dirs(root: Path, settings: Settings) -> None:
    data = _resolve(root, settings.data_dir)
    logs = _resolve(root, settings.logs_dir)
    for p in (data, logs / "screenshots", logs / "application_logs"):
        p.mkdir(parents=True, exist_ok=True)
    for p in (data, logs):
        p.chmod(0o700)


def ensure_dry_run(settings_path: Path, prompter: Prompter, console: Console) -> None:
    if not settings_path.exists():
        settings_path.write_text("# See README.md for every setting. Defaults apply to anything not listed.\n"
                                 "dry_run: true\napproval:\n  mode: manual\n")
        console.print(f"Created {settings_path.name} with dry_run: true.")
        return
    raw = yaml.safe_load(settings_path.read_text()) or {}
    if raw.get("dry_run") is False:
        console.print("[yellow]config.yaml has dry_run: false (live submissions).[/yellow]")
        if prompter.confirm("restore_dry_run", "Switch back to dry_run: true (recommended until handlers are validated)?", True):
            text = settings_path.read_text()
            lines = ["dry_run: true" if ln.strip().startswith("dry_run:") and not ln.startswith(" ") else ln
                     for ln in text.splitlines()]
            settings_path.write_text("\n".join(lines) + "\n")


def _load_settings_file(settings_path: Path) -> Settings:
    raw = yaml.safe_load(settings_path.read_text()) if settings_path.exists() else None
    settings = Settings.model_validate(raw or {})
    backend = os.environ.get("IA_LOCAL_BACKEND")
    if backend in ("mlx", "ollama"):
        settings.local_llm.backend = backend  # type: ignore[assignment]
    return settings


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------
def run_setup(settings_path: Path | str, profile_path: Path | str, *, env_path: Path | str | None = None,
              prompter: Prompter | None = None, probe: SystemProbe | None = None,
              console: Console | None = None, check_system: bool = True) -> None:
    settings_path, profile_path = Path(settings_path), Path(profile_path)
    root = settings_path.parent
    env_path = Path(env_path) if env_path else root / ".env"
    console = console or Console()
    prompter = prompter or RichPrompter(console)
    probe = probe or SystemProbe()

    console.rule("Internship Agent setup")
    ensure_dry_run(settings_path, prompter, console)
    settings = _load_settings_file(settings_path)

    if check_system:
        console.print("\n[bold]Prerequisites[/bold]")
        print_checks(check_prerequisites(settings, prompter, probe, console), console)

    # Profile
    console.print(f"\n[bold]Profile[/bold] -> {profile_path}")
    existing: dict = {}
    if profile_path.exists():
        loaded = yaml.safe_load(profile_path.read_text()) or {}
        if not isinstance(loaded, dict):
            console.print(f"[red]{profile_path} is not a YAML mapping; fix it by hand first.[/red]")
            return
        existing = Profile.model_validate(loaded).model_dump(mode="json")
        # keep the original keys only (do not materialize defaults we did not ask about as edits)
    edit = (not profile_path.exists()) or prompter.confirm(
        "edit_profile", f"{profile_path.name} exists. Review and update it now?", True)
    if edit:
        new = ask_profile(existing or Profile().model_dump(mode="json"), prompter, console)
        before = Profile.model_validate(existing).model_dump(mode="json") if existing else None
        after = Profile.model_validate(new).model_dump(mode="json")
        if before == after and profile_path.exists():
            console.print("No changes to the profile.")
        elif (not profile_path.exists()) or prompter.confirm(
                "overwrite_profile", f"Save changes to {profile_path.name}? (comments in the file are not kept)", True):
            write_preferences(profile_path, new)
            console.print(f"Saved {profile_path} (chmod 600).")

    # Telegram / .env
    env = read_env(env_path)
    updates = ask_telegram(env, prompter, console)
    changed = {k: v for k, v in updates.items() if env.get(k) != v}
    if changed or not env_path.exists():
        write_env(env_path, changed)
        console.print(f"Saved {env_path} (chmod 600).")
    elif env_path.exists() and (env_path.stat().st_mode & 0o077):
        env_path.chmod(0o600)
        console.print(f"Tightened permissions on {env_path} to 600.")
    console.print("Site logins (Workday, iCIMS, others) can be added to .env later; see .env.example.")

    # Resumes and folders
    console.print("\n[bold]Resumes[/bold]")
    print_checks(check_resumes(_resolve(root, settings.resumes_dir), prompter, console), console)
    ensure_dirs(root, settings)

    console.print("\n[bold]Next steps[/bold]")
    console.print(
        "  dry_run stays [bold]true[/bold]: forms are filled but never submitted until you switch to --live.\n"
        "  1. uv run main.py doctor               # re-check everything\n"
        "  2. uv run main.py telegram-test        # confirm the bot can message you\n"
        "  3. uv run main.py login <url>          # sign in once (Workday, iCIMS, ...) in the persistent browser\n"
        "  4. uv run main.py start                # dry-run: poll sources, fill applications, ask questions\n"
        "  5. uv run main.py summary              # see what happened",
        highlight=False,
    )
