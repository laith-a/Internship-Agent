"""Local credentials.

Primary store: ``.env`` at the repo root (git-ignored, must be chmod 600).
Optional fallback: the macOS Keychain (service ``internship-agent``) via ``keyring``.

Credentials are only ever typed into the matching site by deterministic code. They are never
logged, stored in the database, or included in any LLM prompt (local or Codex).

.env keys
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_AUTHORIZED_USER_ID=123456789
  WORKDAY_EMAIL=... / WORKDAY_PASSWORD=...          (shared by all Workday tenants)
  SITE_<DOMAIN>_USERNAME / SITE_<DOMAIN>_PASSWORD     (e.g. SITE_CAREERS_ACME_ICIMS_COM_PASSWORD)
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

try:  # keyring is optional at runtime
    import keyring
    from keyring.errors import KeyringError
except Exception:  # pragma: no cover
    keyring = None  # type: ignore[assignment]
    KeyringError = Exception  # type: ignore[assignment,misc]

SERVICE = "internship-agent"
TELEGRAM_TOKEN = "TELEGRAM_BOT_TOKEN"


def env_file_permissions_ok(path: Path) -> bool:
    if not path.exists():
        return True
    mode = path.stat().st_mode
    return not (mode & (stat.S_IRWXG | stat.S_IRWXO))


def _keychain(key: str) -> str | None:
    if keyring is None or os.environ.get("IA_DISABLE_KEYCHAIN"):
        return None
    try:
        return keyring.get_password(SERVICE, key)
    except KeyringError:
        return None
    except Exception:
        return None


def get_secret(key: str) -> str | None:
    return os.environ.get(key) or _keychain(key)


def set_keychain_secret(key: str, value: str) -> None:
    if keyring is None:
        raise RuntimeError("keyring is not available")
    keyring.set_password(SERVICE, key, value)


def domain_key(domain: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", domain.upper())


def get_site_credentials(domain: str) -> tuple[str, str] | None:
    """Credentials for a site; tries the domain and its parents, then ATS-wide keys."""
    parts = domain.lower().split(".")
    for i in range(len(parts) - 1):
        k = domain_key(".".join(parts[i:]))
        user, pw = get_secret(f"SITE_{k}_USERNAME"), get_secret(f"SITE_{k}_PASSWORD")
        if user and pw:
            return user, pw
    if "myworkdayjobs.com" in domain or "myworkdaysite.com" in domain:
        user, pw = get_secret("WORKDAY_EMAIL"), get_secret("WORKDAY_PASSWORD")
        if user and pw:
            return user, pw
    if "icims.com" in domain:
        user, pw = get_secret("ICIMS_EMAIL"), get_secret("ICIMS_PASSWORD")
        if user and pw:
            return user, pw
    return None


SECRET_ENV_PATTERN = re.compile(r"(TOKEN|PASSWORD|SECRET|API_KEY|COOKIE)", re.I)


def all_secret_values() -> list[str]:
    """Every credential value we know of, for outbound leak checks."""
    vals = [v for k, v in os.environ.items() if SECRET_ENV_PATTERN.search(k) and v and len(v) >= 6]
    tok = get_secret(TELEGRAM_TOKEN)
    if tok:
        vals.append(tok)
    return sorted(set(vals))


def scrubbed_env(keep: tuple[str, ...] = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "CODEX_HOME", "SHELL", "TERM")) -> dict[str, str]:
    """Minimal environment for subprocesses (Codex): no credentials are inherited."""
    return {k: os.environ[k] for k in keep if k in os.environ}
