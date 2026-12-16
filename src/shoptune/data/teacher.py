"""Call an OpenAI-compatible teacher model with retries and on-disk caching.

Inputs:
    Prompt text, a chat-completion base URL, model settings, and optional API
    credentials loaded from the environment.

Outputs:
    Generated response text and aggregate token/cost counters.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

import requests

from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)


def _read_dotenv_value(key: str) -> str | None:
    env_path = Path(".env")
    if not env_path.exists():
        return None
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == key:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                    value = value[1:-1]
                return value or None
    except OSError:
        return None
    return None


class HTTPClient(Protocol):
    """Minimal HTTP client interface used by TeacherClient."""

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> requests.Response:
        """Send a POST request."""
        ...


class TeacherClient:
    """Generate teacher responses from an OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "local",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        cache_dir: str | Path = "data/cache/teacher",
        input_price_per_1k_tokens: float = 0.0,
        output_price_per_1k_tokens: float = 0.0,
        http_client: HTTPClient | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")
        if input_price_per_1k_tokens < 0 or output_price_per_1k_tokens < 0:
            raise ValueError("token prices cannot be negative")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv(api_key_env) or _read_dotenv_value(api_key_env)
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.cache_dir = Path(cache_dir)
        self.input_price_per_1k_tokens = input_price_per_1k_tokens
        self.output_price_per_1k_tokens = output_price_per_1k_tokens
        self.http_client = http_client or requests.Session()
        if self.api_key:
            headers = getattr(self.http_client, "headers", None)
            if isinstance(headers, dict):
                headers["Authorization"] = f"Bearer {self.api_key}"
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    @property
    def endpoint(self) -> str:
        """Return the chat-completions endpoint URL."""
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _cache_key(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int | None,
    ) -> str:
        payload = {
            "base_url": self.base_url,
            "model": self.model,
            "system_prompt": system_prompt,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _read_cache(self, cache_key: str) -> str | None:
        path = self.cache_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            response = payload["response"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            return None
        return response if isinstance(response, str) else None

    def _write_cache(self, cache_key: str, response: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{cache_key}.json"
        temporary_path = path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps({"response": response}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(path)

    def _extract_text(self, payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("teacher response did not contain choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("teacher response choice was malformed")
        message = first.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return str(message["content"])
        text = first.get("text")
        if isinstance(text, str):
            return text
        raise ValueError("teacher response did not contain message text")

    def _extract_usage(self, payload: dict[str, Any]) -> tuple[int, int]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return 0, 0
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        return (
            input_tokens if isinstance(input_tokens, int) else 0,
            output_tokens if isinstance(output_tokens, int) else 0,
        )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate one response, reusing a cache entry when available."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        cache_key = self._cache_key(prompt, system_prompt, temperature, max_tokens)
        cached = self._read_cache(cache_key)
        if cached is not None:
            LOGGER.info("teacher_cache_hit", cache_key=cache_key)
            return cached

        messages: list[dict[str, str]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            request_payload["max_tokens"] = max_tokens

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.http_client.post(
                    self.endpoint,
                    json=request_payload,
                    timeout=self.timeout,
                )
                if response.status_code >= 400:
                    raise requests.HTTPError(
                        f"teacher returned HTTP {response.status_code}",
                        response=response,
                    )
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("teacher response was not a JSON object")
                text = self._extract_text(payload)
                input_tokens, output_tokens = self._extract_usage(payload)
                cost = (
                    input_tokens / 1000 * self.input_price_per_1k_tokens
                    + output_tokens / 1000 * self.output_price_per_1k_tokens
                )
                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens
                self.total_cost_usd += cost
                self._write_cache(cache_key, text)
                LOGGER.info(
                    "teacher_request_complete",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost,
                    total_cost_usd=self.total_cost_usd,
                )
                return text
            except (requests.RequestException, ValueError, json.JSONDecodeError) as error:
                last_error = error
                if attempt == self.max_retries:
                    break
                time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))

        raise RuntimeError(
            f"teacher request failed after {self.max_retries} attempts"
        ) from last_error

    def log_total_spend(self) -> None:
        """Log aggregate token and estimated cost counters."""
        LOGGER.info(
            "teacher_total_spend",
            input_tokens=self.total_input_tokens,
            output_tokens=self.total_output_tokens,
            total_cost_usd=self.total_cost_usd,
        )
