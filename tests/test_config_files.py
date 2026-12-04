from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from core.config import Settings
from core.profile import Profile

ROOT = Path(__file__).resolve().parents[1]


def _unknown_keys(model: type[BaseModel], data: dict, prefix: str = "") -> list[str]:
    """Keys in ``data`` that the pydantic model does not define (pydantic ignores them silently)."""
    bad: list[str] = []
    fields = model.model_fields
    for key, value in data.items():
        path = f"{prefix}{key}"
        if key not in fields:
            bad.append(path)
            continue
        ann = fields[key].annotation
        sub = ann if isinstance(ann, type) and issubclass(ann, BaseModel) else None
        if sub and isinstance(value, dict):
            bad += _unknown_keys(sub, value, path + ".")
        # list[Model] (e.g. watcher companies, education)
        args = getattr(ann, "__args__", ()) or ()
        if args and isinstance(args[0], type) and issubclass(args[0], BaseModel) and isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict):
                    bad += _unknown_keys(args[0], item, f"{path}.{i}.")
    return bad


def _all_keys(model: type[BaseModel], prefix: str = "") -> set[str]:
    out = set()
    for name, f in model.model_fields.items():
        out.add(prefix + name)
        if isinstance(f.annotation, type) and issubclass(f.annotation, BaseModel):
            out |= _all_keys(f.annotation, f"{prefix}{name}.")
    return out


def _flat_keys(data: dict, prefix: str = "") -> set[str]:
    out = set()
    for k, v in data.items():
        out.add(prefix + k)
        if isinstance(v, dict) and k != "per_domain_min_interval_s":
            out |= _flat_keys(v, f"{prefix}{k}.")
    return out


def test_unknown_key_detector_works() -> None:
    assert _unknown_keys(Settings, {"dry_run": True, "local_llm": {"mlx": {"modle": "x"}}}) == ["local_llm.mlx.modle"]


def test_config_yaml_loads_without_unknown_keys() -> None:
    data = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert _unknown_keys(Settings, data) == []
    s = Settings.model_validate(data)
    assert s.dry_run is True
    assert s.approval.mode == "manual"
    assert s.local_llm.backend == "mlx"
    assert s.local_llm.mlx.model == "mlx-community/Qwen3.5-9B-4bit"
    assert s.local_llm.model == "qwen3.5:9b" and s.local_llm.num_ctx == 8192
    assert s.codex.daily_call_limit == 20
    assert s.browser.max_concurrent_workflows == 1
    assert s.sources.jobright_github.repos
    assert s.generic_agent.allow_browser_use_python is False


def test_config_yaml_documents_every_setting_with_defaults() -> None:
    """Every model field is present, and committed values match the code defaults."""
    data = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert _all_keys(Settings) <= _flat_keys(data)
    assert Settings.model_validate(data).model_dump() == Settings().model_dump()


def test_preferences_example_parses() -> None:
    data = yaml.safe_load((ROOT / "preferences.example.txt").read_text())
    assert _unknown_keys(Profile, data) == []
    p = Profile.model_validate(data)
    assert _all_keys(Profile) <= _flat_keys(data)
    assert p.personal.first_name == "Alex" and p.personal.last_name == "Example"
    assert p.personal.email.endswith("@example.com")
    # work authorization is never prefilled
    assert all(v is None for v in p.work_authorization.model_dump().values())
    assert p.eeo.gender.lower().startswith("decline")
    assert p.primary_education.graduation_date == "2028-05"


def test_candidate_facts_example_keys() -> None:
    facts = json.loads((ROOT / "resumes" / "candidate_facts.example.json").read_text())
    allowed = {"skills", "background_facts", "swe_summary", "pm_summary", "current_company"}
    keys = {k for k in facts if not k.startswith("_")}
    assert keys == allowed
    assert isinstance(facts["skills"], list) and isinstance(facts["background_facts"], list)
    Profile.model_validate({k: facts[k] for k in allowed})
    text = json.dumps(facts)
    assert "@" not in text and "http" not in text  # no contact details in facts sent to Codex


def test_env_example_has_no_secrets() -> None:
    text = (ROOT / ".env.example").read_text()
    for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_AUTHORIZED_USER_ID", "WORKDAY_EMAIL", "WORKDAY_PASSWORD",
                "ICIMS_EMAIL", "ICIMS_PASSWORD", "OLLAMA_HOST", "IA_LOCAL_MODEL", "IA_LOCAL_BACKEND", "IA_DRY_RUN",
                "SITE_", "chmod 600"):
        assert key in text, key
    for line in text.splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        assert value.strip() == "", f"{key} must be empty in .env.example"
    assert not re.search(r"\d{8,10}:[A-Za-z0-9_-]{30,}", text)  # Telegram bot token shape
    assert not re.search(r"(sk-|ghp_|xox[bp]-)[A-Za-z0-9]{10,}", text)


def test_gitignore_protects_personal_files() -> None:
    gi = (ROOT / ".gitignore").read_text().splitlines()
    for entry in (".env", "preferences.txt", "resumes/*", "data/", "logs/", "!resumes/candidate_facts.example.json"):
        assert entry in gi
