"""Safe, execution-free configuration & secret loader compatible with homelab-ai-assistant."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# Same strict allowlist & character hygiene philosophy as _ai_secrets_parse in homelab-ai.plugin.zsh
ALLOWED_SECRET_NAMES = frozenset(
    {
        "LLAMA35B_API_KEY",
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_API_KEY",
        "BRAVE_API_KEY",
        "EXA_API_KEY",
        "TAVILY_API_KEY",
        "LLAMA_35B_HOST",
    }
)

_ASSIGN_RE = re.compile(r"^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SAFE_VALUE_RE = re.compile(r"^[A-Za-z0-9._:/@%+=-]*$")


def parse_secrets_file(path: Path) -> dict[str, str]:
    """Read a homelab-ai secrets file safely without shell execution (all-or-nothing)."""
    if not path.is_file() or not os.access(path, os.R_OK):
        return {}

    parsed: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _ASSIGN_RE.match(line.rstrip("\r"))
        if not m:
            return {}
        name, raw_val = m.group(1), m.group(2).rstrip()
        if name not in ALLOWED_SECRET_NAMES:
            return {}
        if (
            len(raw_val) >= 2
            and raw_val[0] == '"'
            and raw_val[-1] == '"'
            and not any(ch in raw_val[1:-1] for ch in ("$", "`", "\\"))
        ) or (len(raw_val) >= 2 and raw_val[0] == "'" and raw_val[-1] == "'"):
            val = raw_val[1:-1]
        else:
            val = raw_val

        if not _SAFE_VALUE_RE.match(val):
            return {}
        parsed[name] = val

    return parsed


def _parse_simple_host_override(config_local: Path) -> str | None:
    """Extract LLAMA_35B_HOST from ~/.config/zsh-ia/config.local if present."""
    if not config_local.is_file():
        return None
    try:
        for line in config_local.read_text(encoding="utf-8").splitlines():
            m = _ASSIGN_RE.match(line.strip())
            if m and m.group(1) == "LLAMA_35B_HOST":
                val = m.group(2).strip().strip("\"'")
                if _SAFE_VALUE_RE.match(val) and val:
                    return val
    except OSError:
        pass
    return None


@dataclass(frozen=True)
class HomelabAIConfig:
    host: str
    api_key: str

    @property
    def base_url(self) -> str:
        if self.host.startswith(("http://", "https://")):
            return self.host.rstrip("/")
        return f"http://{self.host.rstrip('/')}"


def load_homelab_ai_config(
    host_override: str | None = None,
    api_key_override: str | None = None,
) -> HomelabAIConfig:
    """Resolve LLAMA_35B_HOST and LLAMA35B_API_KEY from overrides, env, or homelab-ai cache."""
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))

    secrets: dict[str, str] = {}
    for candidate in (
        Path(os.environ.get("AI_SECRETS_LOCAL", "/Data-Pool/secrets/ia-config.local")),
        Path(os.environ.get("AI_SECRETS_CACHE", xdg_cache / "homelab-ai-secrets.local")),
    ):
        secrets = parse_secrets_file(candidate)
        if secrets:
            break

    host = (
        host_override
        or os.environ.get("REDACT_LLAMA_HOST")
        or os.environ.get("LLAMA_35B_HOST")
        or _parse_simple_host_override(xdg_config / "zsh-ia" / "config.local")
        or secrets.get("LLAMA_35B_HOST")
        or "192.168.1.205:11501"
    ).strip()

    api_key = (
        api_key_override
        or os.environ.get("REDACT_LLAMA_API_KEY")
        or os.environ.get("LLAMA35B_API_KEY")
        or secrets.get("LLAMA35B_API_KEY")
        or "any"
    ).strip()

    if not _SAFE_VALUE_RE.match(api_key):
        api_key = "any"

    return HomelabAIConfig(host=host, api_key=api_key)
