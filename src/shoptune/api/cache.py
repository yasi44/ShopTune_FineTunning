"""Optional Redis response cache with fail-open inference behavior."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any, Protocol

import structlog

from shoptune.api.metrics import CACHE_EVENTS

logger = structlog.get_logger("shoptune.api.cache")


class RedisLike(Protocol):
    """Subset of Redis commands used by the cache wrapper."""

    def get(self, name: Any) -> Any: ...

    def setex(self, name: Any, time: Any, value: Any) -> Any: ...


class ResponseCache:
    """Cache JSON-compatible endpoint values and continue normally on Redis errors."""

    def __init__(self, redis_client: RedisLike, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            raise ValueError("cache TTL must be a positive integer")
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def make_key(endpoint: str, model_alias: str, normalized_input: Any) -> str:
        """Hash endpoint, model, and canonicalized input so raw user data is not in Redis keys."""
        canonical = json.dumps(
            {
                "endpoint": endpoint,
                "model_alias": model_alias,
                "input": _normalize(normalized_input),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"shoptune:response:{digest}"

    def get_or_compute(
        self,
        endpoint: str,
        model_alias: str,
        normalized_input: Any,
        compute: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Return `(value, cache_hit)`; Redis read/write failures fall back to compute."""
        key = self.make_key(endpoint, model_alias, normalized_input)
        try:
            cached = self.redis.get(key)
            if cached is not None:
                if isinstance(cached, bytes):
                    cached = cached.decode("utf-8")
                CACHE_EVENTS.labels(result="hit").inc()
                return json.loads(cached), True
        except Exception as error:
            logger.warning("response_cache_read_failed", error=str(error), endpoint=endpoint)

        CACHE_EVENTS.labels(result="miss").inc()
        value = compute()
        try:
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            self.redis.setex(key, self.ttl_seconds, encoded)
        except Exception as error:
            logger.warning("response_cache_write_failed", error=str(error), endpoint=endpoint)
        return value, False


def _normalize(value: Any) -> Any:
    """Canonicalize JSON input and collapse whitespace without changing letter case."""
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    if isinstance(value, dict):
        return {str(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return value
