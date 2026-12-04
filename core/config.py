"""Settings loading.

Files at the repository root:

* ``config.yaml``       – model and agent settings (no secrets; safe to commit).
* ``preferences.txt``   – your personal preferences and facts (YAML syntax; git-ignored).
* ``.env``              – local credentials (git-ignored, chmod 600).
* ``resumes/``          – swe.pdf, pm.pdf, candidate_facts.json (git-ignored).

Every value has a safe default so the agent runs in dry-run mode with no config at all.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(os.environ.get("IA_HOME", Path(__file__).resolve().parents[1])).resolve()
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "preferences.txt"


class ApprovalSettings(BaseModel):
    # manual: every application waits for an explicit approval (default).
    # auto_simple: auto-submit only when every answer came from the profile/answer bank (no LLM text).
    # auto: submit without review (still never in dry-run).
    mode: Literal["manual", "auto_simple", "auto"] = "manual"


class BrowserSettings(BaseModel):
    profile_dir: str = "data/browser-profile"
    headless: bool = False
    channel: str | None = None  # e.g. "chrome" to use installed Google Chrome; None = bundled Chromium
    page_timeout_ms: int = 30_000
    navigation_timeout_ms: int = 45_000
    block_resource_types: list[str] = Field(default_factory=lambda: ["image", "media", "font"])
    restart_every_n_workflows: int = 12
    max_concurrent_workflows: int = 1
    js_heap_mb: int = 512
    mfa_wait_seconds: int = 300  # how long to keep a page open waiting for you to finish MFA


class MLXSettings(BaseModel):
    """Apple MLX backend (default on Apple Silicon): `mlx_lm.server`, OpenAI-compatible API."""

    host: str = "127.0.0.1"
    port: int = 8080
    model: str = "mlx-community/Qwen3.5-9B-4bit"  # ~5.5 GB unified memory
    fallback_models: list[str] = Field(default_factory=lambda: ["mlx-community/Qwen3-4B-4bit"])
    manage_server: bool = True  # start/stop `mlx_lm.server` automatically
    startup_timeout_s: float = 600.0  # first run downloads the weights
    prompt_cache_bytes: str = "1GB"  # cap on reusable KV caches
    kv_bits: int | None = 8  # quantized KV cache: less memory for long prompts
    extra_args: list[str] = Field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class LocalLLMSettings(BaseModel):
    enabled: bool = True
    backend: Literal["mlx", "ollama"] = "mlx"
    mlx: MLXSettings = Field(default_factory=MLXSettings)
    # Ollama backend (alternative)
    host: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:9b"
    fallback_models: list[str] = Field(default_factory=lambda: ["qwen3:8b"])
    num_ctx: int = 8192  # Ollama context window; MLX is bounded by max_input_chars + num_predict
    num_predict: int = 1024
    temperature: float = 0.1
    timeout_s: float = 120.0
    keep_alive: str = "10m"
    think: bool = False
    max_input_chars: int = 12_000
    failure_threshold: int = 3  # consecutive failures before the circuit breaker opens
    cooldown_s: int = 300


class CodexSettings(BaseModel):
    enabled: bool = True
    binary: str = "codex"
    model: str | None = None
    daily_call_limit: int = 20
    timeout_s: float = 300.0
    retry_on_invalid_output: int = 1  # never retried on usage limits
    max_prompt_chars: int = 9_000
    disabled_features: list[str] = Field(
        default_factory=lambda: [
            "shell_tool",
            "unified_exec",
            "apps",
            "plugins",
            "multi_agent",
            "browser_use",
            "browser_use_external",
            "computer_use",
            "image_generation",
            "hooks",
            "in_app_browser",
            "in_app_local_automation",
            "view_image",
            "tool_suggest",
            "skill_search",
            "goals",
        ]
    )
    extra_args: list[str] = Field(default_factory=list)


class ClaudeCodeSettings(BaseModel):
    """Claude Code CLI (`claude -p`) as a cloud writer: no tools, restricted mode, empty working dir."""

    enabled: bool = True
    binary: str = "claude"
    model: str | None = "sonnet"  # alias for the latest Sonnet; writing quality at moderate cost
    effort: str | None = "low"  # low|medium|high|xhigh|max; short screening answers need little thinking
    daily_call_limit: int = 20
    max_budget_usd: float = 0.25  # hard cap per call (enforced by the CLI)
    timeout_s: float = 300.0
    retry_on_invalid_output: int = 1  # never retried on usage limits
    max_prompt_chars: int = 9_000
    extra_args: list[str] = Field(default_factory=list)


class CloudSettings(BaseModel):
    # Providers tried in order for complex answers and cover letters. A provider that is disabled,
    # over its daily limit, or usage-limited is skipped until it resets.
    order: list[Literal["codex", "claude_code"]] = Field(default_factory=lambda: ["codex", "claude_code"])


class TelegramSettings(BaseModel):
    enabled: bool = True
    authorized_user_id: int = 0
    question_reminder_hours: int = 12


class JobrightSource(BaseModel):
    enabled: bool = True
    repos: list[str] = Field(
        default_factory=lambda: [
            "jobright-ai/2026-Software-Engineer-Internship@master",
            "jobright-ai/2026-Product-Management-Internship@master",
        ]
    )
    poll_interval_minutes: int = 120


class WatchedCompany(BaseModel):
    name: str
    ats: Literal["greenhouse", "lever", "ashby", "smartrecruiters"]
    board: str  # board token / company slug


class WatcherSource(BaseModel):
    enabled: bool = True
    poll_interval_minutes: int = 180
    use_local_llm: bool = True  # local model double-checks ambiguous postings
    companies: list[WatchedCompany] = Field(default_factory=list)


class SourceSettings(BaseModel):
    jobright_github: JobrightSource = Field(default_factory=JobrightSource)
    watcher: WatcherSource = Field(default_factory=WatcherSource)


class TargetingSettings(BaseModel):
    role_types: list[Literal["swe", "pm"]] = Field(default_factory=lambda: ["swe", "pm"])
    exclude_title_keywords: list[str] = Field(
        default_factory=lambda: ["senior", "staff", "principal", "manager ii", "director", "phd", "new grad", "full-time"]
    )
    locations_include: list[str] = Field(default_factory=list)  # empty = any
    remote_ok: bool = True
    max_applications_per_day: int = 25


class RateLimitSettings(BaseModel):
    default_min_interval_s: float = 8.0
    per_domain_min_interval_s: dict[str, float] = Field(
        default_factory=lambda: {"jobright.ai": 15.0, "myworkdayjobs.com": 20.0}
    )
    respect_robots_for_applications: bool = True
    user_agent: str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    robots_agent_name: str = "internship-agent"


class GenericAgentSettings(BaseModel):
    backend: Literal["builtin", "browser_use"] = "builtin"
    max_steps: int = 25
    max_snapshot_chars: int = 9_000
    # browser-use 1.x executes model-written Python (NOT sandboxed). Opt-in only, navigation only.
    allow_browser_use_python: bool = False


class Settings(BaseModel):
    data_dir: str = "data"
    dry_run: bool = True
    approval: ApprovalSettings = Field(default_factory=ApprovalSettings)
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    local_llm: LocalLLMSettings = Field(default_factory=LocalLLMSettings)
    codex: CodexSettings = Field(default_factory=CodexSettings)
    claude_code: ClaudeCodeSettings = Field(default_factory=ClaudeCodeSettings)
    cloud: CloudSettings = Field(default_factory=CloudSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    sources: SourceSettings = Field(default_factory=SourceSettings)
    targeting: TargetingSettings = Field(default_factory=TargetingSettings)
    rate_limits: RateLimitSettings = Field(default_factory=RateLimitSettings)
    generic_agent: GenericAgentSettings = Field(default_factory=GenericAgentSettings)
    max_attempts_per_job: int = 3
    poll_interval_s: float = 5.0
    profile_path: str = "preferences.txt"
    resumes_dir: str = "resumes"
    logs_dir: str = "logs"

    @field_validator("data_dir", "profile_path")
    @classmethod
    def _no_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("path must not be empty")
        return v

    # ----- derived paths -------------------------------------------------
    def resolve(self, p: str | Path) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def data_path(self) -> Path:
        return self.resolve(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "applications.db"

    @property
    def answer_bank_path(self) -> Path:
        return self.data_path / "answer_bank.json"

    @property
    def resumes_path(self) -> Path:
        return self.resolve(self.resumes_dir)

    @property
    def candidate_facts_path(self) -> Path:
        return self.resumes_path / "candidate_facts.json"

    @property
    def logs_path(self) -> Path:
        return self.resolve(self.logs_dir)

    @property
    def screenshots_path(self) -> Path:
        return self.logs_path / "screenshots"

    @property
    def app_logs_path(self) -> Path:
        return self.logs_path / "application_logs"

    @property
    def browser_profile_path(self) -> Path:
        return self.resolve(self.browser.profile_dir)

    @property
    def artifacts_path(self) -> Path:
        return self.data_path / "artifacts"

    def ensure_dirs(self) -> None:
        for p in (self.data_path, self.artifacts_path, self.browser_profile_path, self.resumes_path,
                  self.screenshots_path, self.app_logs_path):
            p.mkdir(parents=True, exist_ok=True)
        for p in (self.data_path, self.logs_path, self.browser_profile_path):
            os.chmod(p, 0o700)


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_settings(path: Path | None = None) -> Settings:
    load_dotenv()
    path = path or Path(os.environ.get("IA_SETTINGS", DEFAULT_SETTINGS_PATH))
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    settings = Settings.model_validate(data)
    # Environment overrides for the few values people commonly flip.
    if os.environ.get("IA_DRY_RUN") is not None:
        settings.dry_run = os.environ["IA_DRY_RUN"].lower() not in ("0", "false", "no")
    if os.environ.get("TELEGRAM_AUTHORIZED_USER_ID"):
        settings.telegram.authorized_user_id = int(os.environ["TELEGRAM_AUTHORIZED_USER_ID"])
    if os.environ.get("OLLAMA_HOST"):
        settings.local_llm.host = os.environ["OLLAMA_HOST"]
    if os.environ.get("IA_LOCAL_BACKEND"):
        settings.local_llm.backend = os.environ["IA_LOCAL_BACKEND"]  # type: ignore[assignment]
    if os.environ.get("IA_LOCAL_MODEL"):
        if settings.local_llm.backend == "mlx":
            settings.local_llm.mlx.model = os.environ["IA_LOCAL_MODEL"]
        else:
            settings.local_llm.model = os.environ["IA_LOCAL_MODEL"]
    return settings
