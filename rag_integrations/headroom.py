"""Headroom transport adapter for the minimal RAG CLI."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional


def env_or_value(value: Optional[str], env_name: str) -> Optional[str]:
    return value if value else os.environ.get(env_name)


def validate_generation_config(base_url: Optional[str], model: Optional[str]) -> None:
    if base_url and model:
        return
    raise RuntimeError("Missing API configuration. Set OPENAI_BASE_URL, OPENAI_MODEL or pass flags.")


def resolve_headroom_transport(
    base_url: Optional[str],
    api_key: Optional[str],
    model: Optional[str],
    headroom_base_url: Optional[str] = None,
    headroom_api_key: Optional[str] = None,
    base_url_env: str = "OPENAI_BASE_URL",
    api_key_env: str = "OPENAI_API_KEY",
    model_env: str = "OPENAI_MODEL",
    headroom_base_url_env: str = "HEADROOM_BASE_URL",
    headroom_api_key_env: str = "HEADROOM_API_KEY",
) -> Dict[str, Any]:
    """Resolve the generation target, preferring a Headroom proxy when configured."""
    direct_base_url = env_or_value(base_url, base_url_env)
    direct_api_key = env_or_value(api_key, api_key_env)
    model_value = env_or_value(model, model_env)
    headroom_base_value = env_or_value(headroom_base_url, headroom_base_url_env) or env_or_value(
        headroom_base_url, "HEADROOM_PROXY_BASE_URL"
    )
    headroom_api_key_value = env_or_value(headroom_api_key, headroom_api_key_env) or env_or_value(
        headroom_api_key, "HEADROOM_PROXY_API_KEY"
    )

    resolved_base_url = headroom_base_value or direct_base_url
    resolved_api_key = headroom_api_key_value if headroom_api_key_value is not None else direct_api_key

    validate_generation_config(resolved_base_url, model_value)

    return {
        "base_url": resolved_base_url or "",
        "api_key": resolved_api_key or "",
        "model": model_value or "",
        "transport": {
            "direct_base_url": direct_base_url,
            "headroom_base_url": headroom_base_value,
            "resolved_base_url": resolved_base_url,
            "using_headroom_proxy": bool(headroom_base_value),
            "transport_layer": "headroom_proxy" if headroom_base_value else "direct",
            "api_key_source": "headroom" if headroom_api_key_value is not None else ("direct" if direct_api_key else "none"),
        },
    }
