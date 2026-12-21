"""Stateless OpenAI-compatible client for Homelab llama-server (CT 106 :11501).

PRIVACY INVARIANT:
- Calls llama-server directly with strict JSON schema constrained output.
- NEVER calls or touches MEMORY_API (192.168.1.206:5000) or ~/.cache/homelab-ai-memory.txt.
- Forces NO_PROXY for private LAN requests so local shell proxies do not intercept LAN traffic.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import HomelabAIConfig, load_homelab_ai_config


REDACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "exact_text": {"type": "string"},
                },
                "required": ["category", "exact_text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AIStatus:
    reachable: bool
    host: str
    model: str | None = None
    error: str | None = None


def _build_direct_opener() -> urllib.request.OpenerDirector:
    """Bypass HTTP(S)_PROXY for direct LAN calls to llama-server."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_ai_status(config: HomelabAIConfig | None = None, timeout: float = 2.5) -> AIStatus:
    cfg = config or load_homelab_ai_config()
    opener = _build_direct_opener()

    try:
        health_req = urllib.request.Request(f"{cfg.base_url}/health")
        with opener.open(health_req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if body.get("status") not in ("ok", "loading model"):
                return AIStatus(reachable=False, host=cfg.host, error=f"status={body}")
    except Exception as exc:
        return AIStatus(reachable=False, host=cfg.host, error=str(exc))

    model_id: str | None = None
    try:
        models_req = urllib.request.Request(
            f"{cfg.base_url}/v1/models",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
        )
        with opener.open(models_req, timeout=timeout) as resp:
            mbody = json.loads(resp.read().decode("utf-8"))
            data = mbody.get("data") or []
            if data and isinstance(data[0], dict):
                model_id = data[0].get("id")
    except Exception:
        model_id = "qwen3.6-35b-abl (auth-protected)"

    return AIStatus(reachable=True, host=cfg.host, model=model_id)


def extract_sensitive_terms_with_ai(
    page_texts: list[tuple[int, str]],
    instruction: str,
    config: HomelabAIConfig | None = None,
    timeout: float = 90.0,
) -> tuple[list[tuple[str, str]], bool]:
    """Extract verbatim substrings matching `instruction` across pages via llama-server.

    Returns (matches, truncated), where truncated means later document text was not sent.
    """
    cfg = config or load_homelab_ai_config()
    opener = _build_direct_opener()

    joined_pages = "\n\n".join(
        f"--- PAGE {page_num + 1} ---\n{txt.strip()}"
        for page_num, txt in page_texts
        if txt and txt.strip()
    )
    if not joined_pages.strip():
        return [], False

    # Keep well inside CT 106's 131k ctx while ensuring fast <5s prefill
    max_chars = 60_000
    truncated = len(joined_pages) > max_chars
    if truncated:
        joined_pages = joined_pages[:max_chars]

    system_prompt = (
        "You are a precision PDF redaction assistant running locally. "
        "Identify every sensitive value in the document that matches the user's redaction instruction. "
        "CRITICAL RULES:\n"
        "1. `exact_text` MUST be copied VERBATIM character-for-character as it appears in the document "
        "(do NOT mask it, do NOT include surrounding field labels like 'SSN:' unless requested).\n"
        "2. Never invent text not present in the document.\n"
        "3. Return ONLY valid JSON matching the schema."
    )

    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Redaction instruction: {instruction}\n\nDocument text:\n{joined_pages}",
            },
        ],
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "redaction_matches",
                "strict": True,
                "schema": REDACTION_JSON_SCHEMA,
            },
        },
    }

    req = urllib.request.Request(
        f"{cfg.base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key}",
        },
        method="POST",
    )

    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"llama-server HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"llama-server request failed ({cfg.host}): {exc}") from exc

    content = (
        raw.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
    ).strip()
    if not content:
        return [], truncated

    parsed = json.loads(content)
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for item in parsed.get("matches", []):
        cat = str(item.get("category") or "AI Match").strip()
        val = str(item.get("exact_text") or "").strip()
        if len(val) >= 2 and (cat, val) not in seen:
            seen.add((cat, val))
            out.append((cat, val))
    return out, truncated
