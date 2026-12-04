from __future__ import annotations

import io
import stat
from pathlib import Path

import pytest
import yaml
from rich.console import Console

from core.profile import Profile
from services.setup_wizard import CmdResult, SystemProbe, check_prerequisites, read_env, run_setup, write_env
from core.config import Settings


class FakePrompter:
    """Answers by key; a missing key behaves like pressing Enter (keep the default)."""

    def __init__(self, answers: dict | None = None, confirms: dict | None = None):
        self.answers = answers or {}
        self.confirms = confirms or {}
        self.asked: list[str] = []
        self.defaults: dict[str, object] = {}

    def ask(self, key, prompt, default=None, *, password=False, choices=None):
        self.asked.append(key)
        self.defaults[key] = default
        v = self.answers.get(key, "")
        if choices and v and v not in choices:
            raise AssertionError(f"{v!r} not in {choices}")
        return v if v != "" else default

    def confirm(self, key, prompt, default=True):
        self.asked.append(key)
        return self.confirms.get(key, default)

    def ask_int(self, key, prompt, default=None):
        self.asked.append(key)
        self.defaults[key] = default
        v = self.answers.get(key)
        return default if v is None else int(v)


class FakeProbe(SystemProbe):
    def __init__(self, tmp: Path, **kw):
        self.calls: list[list[str]] = []
        tools = kw.pop("tools", {"uv", "codex"})

        def run(cmd, timeout=30.0):
            self.calls.append(list(cmd))
            if cmd[:2] == ["codex", "--help"]:
                return CmdResult(0, "Commands:\n  exec\n  login\n")
            if cmd[:3] == ["codex", "login", "--help"]:
                return CmdResult(0, "Commands:\n  status  Show login status\n")
            if cmd[:3] == ["codex", "login", "status"]:
                return CmdResult(0, "Logged in using ChatGPT\n")
            return CmdResult(kw.get("chromium_rc", 0), "")

        super().__init__(
            which=lambda name: f"/usr/local/bin/{name}" if name in tools else None,
            run=run,
            http_get_json=lambda url: kw.get("tags"),
            machine=lambda: kw.get("machine", "arm64"),
            mlx_importable=lambda: True,
            python_version=(3, 12),
            hf_cache_dir=tmp / "hf",
        )


ANSWERS = {
    "personal.first_name": "Jordan",
    "personal.last_name": "Testperson",
    "personal.email": "jordan@example.org",
    "education.0.school": "Test University",
    "education.0.graduation_date": "2028-05",
    "work_authorization.authorized_to_work_us": "yes",
    "work_authorization.requires_sponsorship_now": "no",
    "preferences.previously_employed_by": "Initech, Globex",
    "telegram_token": "123456:fake-token-for-tests",
    "telegram_user_id": "42",
}


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "config.yaml", tmp_path / "preferences.txt", tmp_path / ".env"


def _console() -> Console:
    return Console(file=io.StringIO(), width=120)


def test_first_run_writes_files(tmp_path: Path) -> None:
    cfg, prefs, env = _paths(tmp_path)
    probe = FakeProbe(tmp_path)
    run_setup(cfg, prefs, env_path=env, prompter=FakePrompter(ANSWERS), probe=probe, console=_console())

    assert yaml.safe_load(cfg.read_text())["dry_run"] is True
    data = yaml.safe_load(prefs.read_text())
    p = Profile.model_validate(data)
    assert p.personal.first_name == "Jordan" and p.personal.email == "jordan@example.org"
    assert p.personal.phone is None and p.personal.location.city is None  # skipped -> null
    assert p.work_authorization.authorized_to_work_us is True
    assert p.work_authorization.requires_sponsorship_now is False
    assert p.work_authorization.requires_sponsorship_future is None  # never guessed
    assert p.preferences.previously_employed_by == ["Initech", "Globex"]
    assert p.education[0].school == "Test University"
    assert p.eeo.gender.startswith("Decline")
    assert data["personal"]["preferred_name"] is None  # explicit null in the file
    assert stat.S_IMODE(prefs.stat().st_mode) == 0o600

    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    e = read_env(env)
    assert e["TELEGRAM_BOT_TOKEN"] == "123456:fake-token-for-tests"
    assert e["TELEGRAM_AUTHORIZED_USER_ID"] == "42"

    assert (tmp_path / "data").is_dir() and (tmp_path / "logs" / "screenshots").is_dir()
    assert (tmp_path / "logs" / "application_logs").is_dir()
    assert (tmp_path / "resumes" / "candidate_facts.json").exists()
    # Codex: only --help / login status, never a model call
    assert not any("exec" in c for c in probe.calls if c and c[0] == "codex")


def test_all_skipped_gives_nulls(tmp_path: Path) -> None:
    cfg, prefs, env = _paths(tmp_path)
    run_setup(cfg, prefs, env_path=env, prompter=FakePrompter(), probe=FakeProbe(tmp_path), console=_console(),
              check_system=False)
    p = Profile.model_validate(yaml.safe_load(prefs.read_text()))
    assert p.personal.first_name is None and p.personal.email is None
    assert p.education == []
    assert all(v is None for v in p.work_authorization.model_dump().values())
    assert "TELEGRAM_BOT_TOKEN" not in read_env(env)
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_rerun_keeps_values_and_shows_defaults(tmp_path: Path) -> None:
    cfg, prefs, env = _paths(tmp_path)
    run_setup(cfg, prefs, env_path=env, prompter=FakePrompter(ANSWERS), probe=FakeProbe(tmp_path), console=_console(),
              check_system=False)
    env.write_text(env.read_text() + "WORKDAY_EMAIL=me@example.org\n")
    env.chmod(0o644)

    second = FakePrompter({"personal.phone": "555-000-1111", "personal.email": "-"})
    run_setup(cfg, prefs, env_path=env, prompter=second, probe=FakeProbe(tmp_path), console=_console(),
              check_system=False)
    assert second.defaults["personal.first_name"] == "Jordan"
    assert second.defaults["work_authorization.authorized_to_work_us"] == "yes"
    assert second.defaults["work_authorization.requires_sponsorship_future"] == "skip"
    assert second.defaults["telegram_user_id"] == 42

    p = Profile.model_validate(yaml.safe_load(prefs.read_text()))
    assert p.personal.first_name == "Jordan" and p.personal.phone == "555-000-1111"
    assert p.personal.email is None  # cleared with "-"
    assert p.preferences.previously_employed_by == ["Initech", "Globex"]
    e = read_env(env)
    assert e["TELEGRAM_BOT_TOKEN"] == "123456:fake-token-for-tests"  # Enter keeps the token
    assert e["WORKDAY_EMAIL"] == "me@example.org"  # other lines untouched
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_declining_overwrite_keeps_file(tmp_path: Path) -> None:
    cfg, prefs, env = _paths(tmp_path)
    prefs.write_text("personal:\n  first_name: Sam  # my comment\n")
    before = prefs.read_text()
    pr = FakePrompter({"personal.first_name": "Other"}, confirms={"overwrite_profile": False})
    run_setup(cfg, prefs, env_path=env, prompter=pr, probe=FakeProbe(tmp_path), console=_console(), check_system=False)
    assert prefs.read_text() == before
    pr2 = FakePrompter({"personal.first_name": "Other"}, confirms={"edit_profile": False})
    run_setup(cfg, prefs, env_path=env, prompter=pr2, probe=FakeProbe(tmp_path), console=_console(), check_system=False)
    assert prefs.read_text() == before
    assert "personal.first_name" not in pr2.asked


def test_dry_run_restored_only_with_confirm(tmp_path: Path) -> None:
    cfg, prefs, env = _paths(tmp_path)
    cfg.write_text("# comment kept\ndry_run: false\napproval:\n  mode: manual\n")
    run_setup(cfg, prefs, env_path=env, prompter=FakePrompter(confirms={"restore_dry_run": False}),
              probe=FakeProbe(tmp_path), console=_console(), check_system=False)
    assert yaml.safe_load(cfg.read_text())["dry_run"] is False
    run_setup(cfg, prefs, env_path=env, prompter=FakePrompter(), probe=FakeProbe(tmp_path), console=_console(),
              check_system=False)
    assert yaml.safe_load(cfg.read_text())["dry_run"] is True
    assert cfg.read_text().startswith("# comment kept")


def test_prerequisites_mlx(tmp_path: Path) -> None:
    probe = FakeProbe(tmp_path, chromium_rc=1)
    pr = FakePrompter(confirms={"install_chromium": False})
    checks = {c.name: c for c in check_prerequisites(Settings(), pr, probe, _console())}
    assert checks["Apple Silicon (MLX)"].ok
    model = checks["MLX model mlx-community/Qwen3.5-9B-4bit"]
    assert not model.ok and "mlx_lm.generate --model mlx-community/Qwen3.5-9B-4bit" in model.fix
    assert not checks["Playwright Chromium"].ok
    assert checks["Codex CLI login"].ok
    assert not any(n.startswith("Ollama") for n in checks)
    assert ["uv", "run", "playwright", "install", "chromium"] not in probe.calls

    (tmp_path / "hf" / "models--mlx-community--Qwen3.5-9B-4bit").mkdir(parents=True)
    probe2 = FakeProbe(tmp_path, chromium_rc=1)
    checks = {c.name: c for c in check_prerequisites(Settings(), FakePrompter(), probe2, _console())}
    assert checks["MLX model mlx-community/Qwen3.5-9B-4bit"].ok
    assert ["uv", "run", "playwright", "install", "chromium"] in probe2.calls  # offered and accepted


def test_prerequisites_ollama(tmp_path: Path) -> None:
    s = Settings()
    s.local_llm.backend = "ollama"
    checks = {c.name: c for c in check_prerequisites(s, FakePrompter(), FakeProbe(tmp_path, tools={"uv"}), _console())}
    assert checks["Ollama installed"].fix == "brew install ollama"
    assert checks["Codex CLI"].ok is False
    tags = {"models": [{"name": "qwen3:8b"}]}
    probe = FakeProbe(tmp_path, tools={"uv", "ollama"}, tags=tags)
    checks = {c.name: c for c in check_prerequisites(s, FakePrompter(), probe, _console())}
    assert checks["Ollama running"].ok
    assert checks["Ollama model qwen3.5:9b"].fix == "ollama pull qwen3.5:9b"
    assert not any(n.startswith("Apple Silicon") for n in checks)


@pytest.mark.parametrize("initial", [None, "# hi\nA=1\nTELEGRAM_BOT_TOKEN=old\n"])
def test_write_env(tmp_path: Path, initial: str | None) -> None:
    env = tmp_path / ".env"
    if initial:
        env.write_text(initial)
    write_env(env, {"TELEGRAM_BOT_TOKEN": "new", "TELEGRAM_AUTHORIZED_USER_ID": "7"})
    e = read_env(env)
    assert e["TELEGRAM_BOT_TOKEN"] == "new" and e["TELEGRAM_AUTHORIZED_USER_ID"] == "7"
    if initial:
        assert e["A"] == "1" and env.read_text().startswith("# hi")
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
