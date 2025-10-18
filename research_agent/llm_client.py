import os
import json
import logging
from typing import Any, Dict, List, Optional

import litellm
from litellm import completion, acompletion, embedding
from httpx import TimeoutException, ConnectError, RemoteProtocolError
from litellm.exceptions import APIError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


logger = logging.getLogger(__name__)


class LLMConfig:
    def __init__(self) -> None:
        # Required key for OpenAI-compatible gateways
        self.api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
        # Support both new OPENAI_BASE_URL and legacy API_BASE_URL for compatibility
        self.base_url: Optional[str] = os.getenv("OPENAI_BASE_URL") or os.getenv("API_BASE_URL")
        # Model defaults: allow OPENAI_MODEL to override existing COMPLETION_MODEL
        self.model: str = (
            os.getenv("OPENAI_MODEL")
            or os.getenv("COMPLETION_MODEL")
            or "gpt-4o-mini-2024-07-18"
        )
        # Optional org header
        self.org: Optional[str] = os.getenv("OPENAI_ORG")
        # Extra headers for custom gateways
        raw_headers = os.getenv("LLM_EXTRA_HEADERS")
        self.extra_headers: Dict[str, str] = {}
        if raw_headers:
            try:
                parsed = json.loads(raw_headers)
                if isinstance(parsed, dict):
                    # Ensure all keys/values are strings
                    self.extra_headers = {str(k): str(v) for k, v in parsed.items()}
            except Exception as e:
                logger.warning(f"Failed to parse LLM_EXTRA_HEADERS as JSON: {e}")
        # Timeouts / retries
        self.timeout_s: float = float(os.getenv("LLM_TIMEOUT", "240"))
        self.max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

    def headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.org:
            # OpenAI-compatible org header
            headers["OpenAI-Organization"] = self.org
        headers.update(self.extra_headers)
        return headers

    def auth_params(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        # Only inject api_key when using an OpenAI-compatible custom base_url to avoid
        # overriding provider-specific env (e.g., OPENROUTER_API_KEY)
        if self.base_url and self.api_key:
            params["api_key"] = self.api_key
        if self.base_url:
            params["base_url"] = self.base_url
        hdrs = self.headers()
        if hdrs:
            params["headers"] = hdrs
        # httpx timeout (seconds)
        params["timeout"] = self.timeout_s
        return params


_config = LLMConfig()


def _should_retry_exc(e: Exception) -> bool:
    # Broadly match transient network / rate limit errors
    return isinstance(
        e,
        (
            TimeoutException,
            ConnectError,
            RemoteProtocolError,
            APIError,
            RateLimitError,
        ),
    ) or any(
        s in str(e).lower()
        for s in [
            "timeout",
            "rate limit",
            "too many requests",
            "connection reset",
            "server disconnected",
            "temporarily unavailable",
        ]
    )


async def llm_acompletion(*, model: Optional[str] = None, messages: List[Dict[str, Any]], **kwargs) -> Any:
    """Unified async chat completion with OpenAI-compatible support.

    Reads OPENAI_* envs and applies base_url/api_key/headers automatically.
    """
    cfg = _config
    params: Dict[str, Any] = {}
    params.update(cfg.auth_params())
    params.update(kwargs)
    params["model"] = model or cfg.model

    last_err: Optional[Exception] = None
    for attempt in range(cfg.max_retries):
        try:
            return await acompletion(messages=messages, **params)
        except Exception as e:  # noqa: BLE001 - retry control
            last_err = e
            if not _should_retry_exc(e) or attempt == cfg.max_retries - 1:
                raise
            logger.info(f"Async LLM retry {attempt+1}/{cfg.max_retries} after error: {e}")
    assert False, f"Unreachable, last error: {last_err}"  # safety


def llm_completion(*, model: Optional[str] = None, messages: List[Dict[str, Any]], **kwargs) -> Any:
    """Unified sync chat completion with OpenAI-compatible support."""
    cfg = _config
    params: Dict[str, Any] = {}
    params.update(cfg.auth_params())
    params.update(kwargs)
    params["model"] = model or cfg.model

    last_err: Optional[Exception] = None
    for attempt in range(cfg.max_retries):
        try:
            return completion(messages=messages, **params)
        except Exception as e:  # noqa: BLE001 - retry control
            last_err = e
            if not _should_retry_exc(e) or attempt == cfg.max_retries - 1:
                raise
            logger.info(f"LLM retry {attempt+1}/{cfg.max_retries} after error: {e}")
    assert False, f"Unreachable, last error: {last_err}"  # safety


def llm_embed(inputs: List[str], *, model: Optional[str] = None, **kwargs) -> List[List[float]]:
    """Create embeddings via OpenAI-compatible gateway using LiteLLM.

    Returns a list of embeddings, one per input text.
    """
    cfg = _config
    params: Dict[str, Any] = {}
    params.update(cfg.auth_params())
    params.update(kwargs)
    params["model"] = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # litellm.embedding supports both list and str input
    resp = embedding(input=inputs, **params)
    # Convert to List[List[float]]
    return [d["embedding"] for d in resp["data"]]


def validate_config(perform_request: bool = False) -> Dict[str, Any]:
    """Validate OPENAI_* configuration.

    If perform_request and api key exists, perform a cheap request.
    """
    info: Dict[str, Any] = {
        "OPENAI_API_KEY_present": bool(_config.api_key),
        "OPENAI_BASE_URL": _config.base_url or "<default>",
        "OPENAI_MODEL": _config.model,
        "OPENAI_ORG": _config.org or "",
        "LLM_EXTRA_HEADERS": _config.extra_headers,
    }

    if not perform_request or not _config.api_key:
        # Just return config check results
        return info

    try:
        # minimal cheap request
        _ = llm_completion(messages=[{"role": "user", "content": "ping"}], model=_config.model)
        info["request_ok"] = True
    except Exception as e:  # noqa: BLE001
        info["request_ok"] = False
        info["error"] = str(e)
    return info
