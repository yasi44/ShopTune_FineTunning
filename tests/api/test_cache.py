"""Redis response cache behavior using fakeredis."""

import time

import fakeredis

from shoptune.api.cache import ResponseCache


def test_cache_miss_then_hit_and_normalizes_whitespace():
    cache = ResponseCache(fakeredis.FakeRedis(decode_responses=True), ttl_seconds=30)
    calls = []

    def compute():
        calls.append(True)
        return {"color": "blue"}

    first, first_hit = cache.get_or_compute(
        "/extract", "model-a", {"text": "blue   cotton\nshirt"}, compute
    )
    second, second_hit = cache.get_or_compute(
        "/extract", "model-a", {"text": "blue cotton shirt"}, compute
    )
    assert first == second == {"color": "blue"}
    assert first_hit is False
    assert second_hit is True
    assert len(calls) == 1


def test_expired_entry_is_recomputed():
    redis = fakeredis.FakeRedis(decode_responses=True)
    cache = ResponseCache(redis, ttl_seconds=1)
    calls = []

    def compute():
        calls.append(True)
        return {"count": len(calls)}

    assert cache.get_or_compute("/x", "model", "input", compute) == ({"count": 1}, False)
    time.sleep(1.05)
    assert cache.get_or_compute("/x", "model", "input", compute) == ({"count": 2}, False)


def test_redis_down_falls_back_to_computation():
    class DownRedis:
        def get(self, _name):
            raise ConnectionError("redis is unavailable")

        def setex(self, _name, _time, _value):
            raise ConnectionError("redis is unavailable")

    cache = ResponseCache(DownRedis(), ttl_seconds=30)
    value, hit = cache.get_or_compute("/x", "model", {"input": "value"}, lambda: {"ok": True})
    assert value == {"ok": True}
    assert hit is False
