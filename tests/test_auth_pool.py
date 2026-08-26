from __future__ import annotations

import io
import json
import pathlib
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from codex_as_api.auth import ChatGPTOAuthUpstreamError, refresh_all, resolve_auth_paths
from codex_as_api.auth_pool import FAILURE_COOLDOWN_SECONDS, AuthPool


@pytest.fixture(autouse=True)
def _disable_server_background_refresh(monkeypatch):
    monkeypatch.setenv("CODEX_AS_API_REFRESH_ALL_INTERVAL", "0")
    monkeypatch.setenv("CODEX_AS_API_HEALTH_CACHE_TTL", "0")
    import codex_as_api.server as server_mod

    server_mod._stop_background_refresh()
    server_mod._stop_background_health_pings()
    server_mod._auth_pool = None
    server_mod._provider = None
    yield
    server_mod._stop_background_refresh()
    server_mod._stop_background_health_pings()


def test_resolve_auth_paths_comma_separated(tmp_path, monkeypatch):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("{}")
    b.write_text("{}")
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    paths = resolve_auth_paths(f"{a}, {b}")
    assert paths == [a, b]


def test_resolve_auth_paths_colon_separated(tmp_path, monkeypatch):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    paths = resolve_auth_paths(f"{a}:{b}")
    assert paths == [a, b]


def test_resolve_auth_paths_windows_drive_not_split(tmp_path, monkeypatch):
    win_path = "C:\\Users\\me\\.codex\\auth.json"
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    paths = resolve_auth_paths(win_path)
    assert paths == [pathlib.Path(win_path)]


def test_resolve_auth_paths_comma_separated_windows_drives(monkeypatch):
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    first = "C:\\Users\\one\\.codex\\auth.json"
    second = "D:\\Users\\two\\.codex\\auth.json"

    assert resolve_auth_paths(f"{first},{second}") == [
        pathlib.Path(first),
        pathlib.Path(second),
    ]


def test_resolve_auth_paths_uniquifies_preserving_order(tmp_path):
    a = tmp_path / "a.json"
    paths = resolve_auth_paths(f"{a},{a},{tmp_path / 'b.json'}")
    assert paths == [a, tmp_path / "b.json"]


def test_resolve_auth_paths_falls_back_to_single_default(monkeypatch):
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    paths = resolve_auth_paths(None)
    assert paths == [pathlib.Path("~/.codex/auth.json").expanduser()]


def test_resolve_auth_paths_reads_auth_paths_env(monkeypatch, tmp_path):
    a = tmp_path / "one.json"
    b = tmp_path / "two.json"
    monkeypatch.setenv("CODEX_AS_API_AUTH_PATHS", f"{a}:{b}")
    assert resolve_auth_paths(None) == [a, b]


def test_resolve_auth_paths_reads_auth_path_env(monkeypatch, tmp_path):
    auth = tmp_path / "solo.json"
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATHS", raising=False)
    monkeypatch.setenv("CODEX_AS_API_AUTH_PATH", str(auth))
    assert resolve_auth_paths(None) == [auth]


def test_auth_pool_pick_uses_random_healthy(make_jwt, tmp_path, monkeypatch):
    def write_auth(path: pathlib.Path, account: str) -> None:
        claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
        path.write_text(
            json.dumps(
                {
                    "tokens": {
                        "access_token": make_jwt({"exp": 9999999999, **claims}),
                        "refresh_token": f"refresh-{account}",
                        "id_token": make_jwt(claims),
                    }
                }
            )
        )

    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    write_auth(first, "acc-a")
    write_auth(second, "acc-b")
    pool = AuthPool([first, second])
    choices = [first, second, first]
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: choices.pop(0))
    assert pool.pick() == first
    assert pool.pick() == second
    assert pool.pick() == first


def test_auth_pool_skips_failed_path(auth_json_factory, tmp_path):
    good = auth_json_factory(account_id="acc-good")
    bad = tmp_path / "missing.json"
    pool = AuthPool([bad, good])
    pool.mark_failure(bad, "refresh failed")
    assert pool.pick() == good
    assert pool.pick() == good


def test_auth_pool_clears_failure_after_cooldown(make_jwt, tmp_path, monkeypatch):
    def write_auth(path: pathlib.Path, account: str) -> None:
        claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
        path.write_text(
            json.dumps(
                {
                    "tokens": {
                        "access_token": make_jwt({"exp": 9999999999, **claims}),
                        "refresh_token": f"refresh-{account}",
                        "id_token": make_jwt(claims),
                    }
                }
            )
        )

    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    write_auth(first, "acc-a")
    write_auth(second, "acc-b")
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    pool.mark_failure(first, "refresh failed")
    assert pool.pick() == second
    now["value"] += FAILURE_COOLDOWN_SECONDS + 1
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    assert pool.pick() == first


def test_refresh_all_refreshes_each_near_expiry(monkeypatch, tmp_path, make_jwt):
    import urllib.request

    def write_auth(path: pathlib.Path, account: str) -> None:
        claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
        path.write_text(
            json.dumps(
                {
                    "tokens": {
                        "access_token": make_jwt({"exp": int(time.time()) + 120, **claims}),
                        "refresh_token": f"refresh-{account}",
                        "id_token": make_jwt(claims),
                    }
                }
            )
        )

    first = tmp_path / "one.json"
    second = tmp_path / "two.json"
    write_auth(first, "acc-one")
    write_auth(second, "acc-two")

    refreshed = {
        account: make_jwt(
            {
                "exp": int(time.time()) + 7200,
                "https://api.openai.com/auth": {"chatgpt_account_id": account},
            }
        )
        for account in ("acc-one", "acc-two")
    }
    calls: list[str] = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            refresh_token = json.loads(self._request.data.decode())["refresh_token"]
            account = refresh_token.removeprefix("refresh-")
            return json.dumps({"access_token": refreshed[account]}).encode()

        def __init__(self, request):
            self._request = request

    def fake_urlopen(request, timeout=30):
        calls.append(json.loads(request.data.decode())["refresh_token"])
        return Response(request)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    results = refresh_all([first, second])

    assert len(results) == 2
    assert all(ok for _, ok, _ in results)
    assert sorted(calls) == ["refresh-acc-one", "refresh-acc-two"]


def test_refresh_all_one_failure_does_not_abort_others(monkeypatch, auth_json_factory, tmp_path, make_jwt):
    import urllib.request

    good = auth_json_factory(
        access_payload={"exp": int(time.time()) + 120},
        account_id="acc-good",
    )
    bad = tmp_path / "missing.json"
    calls = {"count": 0}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "acc-good"}}
            token = make_jwt({"exp": int(time.time()) + 7200, **claims})
            return json.dumps({"access_token": token}).encode()

    def fake_urlopen(request, timeout=30):
        calls["count"] += 1
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    results = refresh_all([bad, good])

    assert results[0][1] is False
    assert results[1][1] is True
    assert calls["count"] == 1


def test_auth_pool_snapshot_uses_resolved_paths(auth_json_factory):
    path = auth_json_factory(account_id="acc-snap")
    pool = AuthPool([path])
    snapshot = pool.snapshot()
    assert snapshot == [
        {
            "id": "account-1",
            "available": True,
            "cooling_down": False,
            "cooldown_remaining_seconds": 0.0,
            "last_error_class": None,
            "last_error_status": None,
        }
    ]


def test_auth_pool_snapshot_exports_error_class_without_message(auth_json_factory):
    path = auth_json_factory(account_id="acc-err")
    pool = AuthPool([path])
    pool.mark_failure(path, ChatGPTOAuthUpstreamError(401, f"token leaked {path}"))
    entry = pool.snapshot()[0]
    assert entry["last_error_class"] == "unauthorized"
    assert entry["last_error_status"] == 401
    assert "token leaked" not in str(entry)
    assert str(path) not in str(entry)


def test_background_refresh_interval_zero_does_not_require_thread(monkeypatch):
    monkeypatch.setenv("CODEX_AS_API_REFRESH_ALL_INTERVAL", "0")
    from codex_as_api import server as server_mod

    server_mod._refresh_thread = None
    server_mod._refresh_stop.clear()
    server_mod._start_background_refresh(0)
    assert server_mod._refresh_thread is None


def test_background_refresh_starts_daemon_thread(monkeypatch, auth_json_factory):
    from codex_as_api import server as server_mod

    auth = auth_json_factory()
    monkeypatch.setattr(server_mod, "resolve_auth_paths", lambda: [auth])
    server_mod._stop_background_refresh()
    server_mod._auth_pool = None
    server_mod._refresh_thread = None
    server_mod._refresh_stop.clear()

    refreshed = threading.Event()

    def fake_refresh_all(_self):
        refreshed.set()
        return [(auth, True, None)]

    monkeypatch.setattr(AuthPool, "refresh_all", fake_refresh_all)
    server_mod._start_background_refresh(1)
    try:
        assert server_mod._refresh_thread is not None
        assert server_mod._refresh_thread.daemon is True
        assert refreshed.wait(timeout=3)
    finally:
        server_mod._stop_background_refresh()


def test_background_health_ping_interval_zero_does_not_require_thread(monkeypatch):
    from codex_as_api import server as server_mod

    server_mod._health_ping_thread = None
    server_mod._health_ping_stop.clear()
    server_mod._start_background_health_pings(0)
    assert server_mod._health_ping_thread is None


def test_background_health_ping_starts_daemon_thread(monkeypatch, auth_json_factory):
    from codex_as_api import server as server_mod

    auth = auth_json_factory()
    monkeypatch.setattr(server_mod, "resolve_auth_paths", lambda: [auth])
    server_mod._stop_background_health_pings()
    server_mod._auth_pool = None
    server_mod._health_ping_thread = None
    server_mod._health_ping_stop.clear()

    pinged = threading.Event()

    def fake_tick():
        pinged.set()

    monkeypatch.setattr(server_mod, "_background_health_ping_tick", fake_tick)
    server_mod._start_background_health_pings(1)
    try:
        assert server_mod._health_ping_thread is not None
        assert server_mod._health_ping_thread.daemon is True
        assert pinged.wait(timeout=3)
    finally:
        server_mod._stop_background_health_pings()


def test_metrics_reports_synthetic_auth_accounts_without_paths(
    auth_json_factory, monkeypatch, tmp_path, make_jwt
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    first = auth_json_factory(account_id="acc-1")
    second = tmp_path / "auth-two.json"
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "acc-2"}}
    second.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": make_jwt({"exp": 9999999999, **claims}),
                    "refresh_token": "refresh-2",
                    "id_token": make_jwt(claims),
                }
            }
        )
    )
    pool = AuthPool([first, second])
    monkeypatch.setattr(server_mod, "_auth_pool", pool)
    server_mod._reset_health_cache()
    monkeypatch.setenv("CODEX_AS_API_METRICS_TOKEN", "test-metrics-token")

    with TestClient(server_mod.app, raise_server_exceptions=False) as test_client:
        response = test_client.get(
            "/metrics",
            headers={"Authorization": "Bearer test-metrics-token"},
        )
    assert response.status_code == 200
    assert "codex_as_api_accounts_configured 2" in response.text
    assert "codex_as_api_accounts_total 2" in response.text
    assert "codex_as_api_accounts_live 2" in response.text
    assert 'account="account-1"' in response.text
    assert 'account="account-2"' in response.text
    assert "access_token" not in response.text
    assert str(first.resolve()) not in response.text
    assert str(second.resolve()) not in response.text


def _write_pool_auth(make_jwt, tmp_path, accounts: list[str]) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    for account in accounts:
        path = tmp_path / f"{account}.json"
        claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
        path.write_text(
            json.dumps(
                {
                    "tokens": {
                        "access_token": make_jwt({"exp": 9999999999, **claims}),
                        "refresh_token": f"refresh-{account}",
                        "id_token": make_jwt(claims),
                    }
                }
            )
        )
        paths.append(path)
    return paths


def test_auth_pool_sticky_conversation_key(make_jwt, tmp_path):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    first_pick = pool.pick("conversation-1")
    second_pick = pool.pick("conversation-1")
    assert first_pick == second_pick


def test_auth_pool_distinct_conversation_keys(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    choices = [first, second, first, second]
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: choices.pop(0))
    picks = {pool.pick(f"conversation-{index}") for index in range(4)}
    assert picks == {first, second}


def test_auth_pool_pick_none_uses_random_choice(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    calls: list[list[pathlib.Path]] = []

    def recording_choice(items):
        calls.append(list(items))
        return items[0]

    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", recording_choice)
    pool.pick()
    pool.pick()
    assert len(calls) == 2
    assert all(set(call) == {first, second} for call in calls)


def test_auth_pool_rate_limited_pin_failover(make_jwt, tmp_path):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    pinned = pool.pick("conversation-rate-limit")
    pool.mark_rate_limited(pinned, "HTTP 429")
    replacement = pool.pick("conversation-rate-limit")
    assert replacement != pinned
    assert pool.pick("conversation-rate-limit") == replacement


def test_auth_pool_rate_limited_repin_sets_fresh_timestamp(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "7200")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    assert pool.pick("conversation-failover") == first
    assert pool._pins["conversation-failover"] == (first, 1000.0)
    pool.mark_rate_limited(first, "HTTP 429")
    now["value"] = 1500.0
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: second)
    assert pool.pick("conversation-failover") == second
    assert pool._pins["conversation-failover"] == (second, 1500.0)


def test_auth_pool_auth_failure_pin_failover(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "7200")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    pinned = pool.pick("conversation-auth-failure")
    assert pinned == first
    pool.mark_failure(pinned, "HTTP 401")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: second)
    replacement = pool.pick("conversation-auth-failure")
    assert replacement != pinned
    assert replacement == second
    assert pool.pick("conversation-auth-failure") == replacement
    assert pool._pins["conversation-auth-failure"] == (second, 1000.0)


def test_auth_pool_rate_limit_cooldown_expires(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_RATE_LIMIT_COOLDOWN", "30")
    pool.mark_rate_limited(first, "HTTP 429")
    replacement = pool.pick("conversation-a")
    assert replacement == second
    now["value"] += 31
    first_entry = pool.snapshot()[0]
    assert first_entry["available"] is True
    assert pool.pick("conversation-a") == replacement


def test_auth_pool_rate_limit_cooldown_independent_from_auth_failure(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_RATE_LIMIT_COOLDOWN", "900")
    pool.mark_failure(first, "refresh failed")
    assert pool.pick("conversation-a") == second
    now["value"] += FAILURE_COOLDOWN_SECONDS + 1
    first_entry = pool.snapshot()[0]
    assert first_entry["available"] is True
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    assert pool.pick() == first
    pool.mark_rate_limited(first, "HTTP 429")
    first_entry = pool.snapshot()[0]
    assert first_entry["available"] is False
    assert first_entry["cooling_down"] is True
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    assert pool.pick("conversation-b") == second


def test_auth_pool_pin_sliding_ttl_refreshes_last_access(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "7200")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    pool.pick("conversation-sliding")
    assert pool._pins["conversation-sliding"] == (first, 1000.0)
    now["value"] += 3600
    assert pool.pick("conversation-sliding") == first
    assert pool._pins["conversation-sliding"] == (first, 4600.0)


def test_auth_pool_pin_expires_after_ttl(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}
    choice_calls: list[list[pathlib.Path]] = []

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "100")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    assert pool.pick("conversation-expire") == first
    now["value"] += 101

    def recording_choice(items):
        choice_calls.append(list(items))
        return second

    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", recording_choice)
    assert pool.pick("conversation-expire") == second
    assert len(choice_calls) == 1
    assert pool._pins["conversation-expire"] == (second, 1101.0)


def test_auth_pool_pin_ttl_zero_disables_stickiness(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    choice_calls: list[list[pathlib.Path]] = []

    def recording_choice(items):
        choice_calls.append(list(items))
        return items[len(choice_calls) - 1]

    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "0")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", recording_choice)
    assert pool.pick("conversation-no-pin") == first
    assert pool.pick("conversation-no-pin") == second
    assert len(choice_calls) == 2
    assert pool._pins == {}


def test_auth_pool_blank_conversation_key_does_not_pin(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    choice_calls: list[list[pathlib.Path]] = []

    def recording_choice(items):
        choice_calls.append(list(items))
        return items[0]

    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", recording_choice)
    for blank_key in ("", "   ", "\t"):
        pool.pick(blank_key)
    assert len(choice_calls) == 3
    assert pool._pins == {}


def test_auth_pool_pick_when_all_unhealthy_falls_back_to_all_paths(make_jwt, tmp_path, monkeypatch):
    first, second, third = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b", "acc-c"])
    pool = AuthPool([first, second, third])
    pool.mark_failure(first, "refresh failed")
    pool.mark_failure(second, "refresh failed")
    pool.mark_rate_limited(third, "HTTP 429")
    fallback_calls: list[list[pathlib.Path]] = []

    def recording_choice(items):
        fallback_calls.append(list(items))
        return items[0]

    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", recording_choice)
    assert pool.pick() in pool.paths
    assert pool.pick("some-key") in pool.paths
    assert set(fallback_calls[0]) == set(pool.paths)
    assert set(fallback_calls[1]) == set(pool.paths)


def test_auth_pool_repin_ttl_zero_is_noop(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "0")
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    pool.pick("conversation")
    assert pool._pins == {}
    pool.repin("conversation", second)
    assert pool._pins == {}


def test_auth_pool_repin_sets_fresh_ttl(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "7200")
    pool.repin("conversation-repin", second)
    assert pool._pins["conversation-repin"] == (second, 1000.0)
    now["value"] += 100
    assert pool.pick("conversation-repin") == second
    assert pool._pins["conversation-repin"] == (second, 1100.0)


def test_auth_pool_pin_store_purges_expired_entries(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 1000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "100")
    monkeypatch.setattr("codex_as_api.auth_pool.PIN_PURGE_THRESHOLD", 2)
    pool._pins["conversation-old-1"] = (first, 800.0)
    pool._pins["conversation-old-2"] = (second, 850.0)
    assert len(pool._pins) == 2
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: first)
    pool.pick("conversation-new")
    assert "conversation-old-1" not in pool._pins
    assert "conversation-old-2" not in pool._pins
    assert pool._pins["conversation-new"] == (first, 1000.0)


def test_auth_pool_pin_store_evicts_oldest_when_still_over_cap(make_jwt, tmp_path, monkeypatch):
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    now = {"value": 5000.0}

    def fake_monotonic() -> float:
        return now["value"]

    monkeypatch.setattr("codex_as_api.auth_pool.time.monotonic", fake_monotonic)
    monkeypatch.setenv("CODEX_AS_API_PIN_TTL", "7200")
    monkeypatch.setattr("codex_as_api.auth_pool.PIN_PURGE_THRESHOLD", 3)
    pool._pins["key-oldest"] = (first, 1000.0)
    pool._pins["key-middle"] = (second, 2000.0)
    pool._pins["key-newer"] = (first, 3000.0)
    assert len(pool._pins) == 3
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: second)
    pool.pick("key-trigger")
    assert len(pool._pins) <= 3
    assert "key-oldest" not in pool._pins
    assert "key-middle" in pool._pins
    assert "key-newer" in pool._pins
    assert "key-trigger" in pool._pins


def test_provider_selects_auth_once_with_codex_metadata(make_jwt, tmp_path, monkeypatch):
    from codex_as_api.messages import Message, MessageRole
    from codex_as_api.provider import ChatGPTOAuthProvider

    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    pick_calls = {"count": 0}
    original_pick = pool.pick

    def counting_pick(conversation_key=None):
        pick_calls["count"] += 1
        return original_pick(conversation_key)

    pool.pick = counting_pick  # type: ignore[method-assign]
    provider = ChatGPTOAuthProvider(
        model="gpt-5.5",
        auth_json_paths=[str(first), str(second)],
        auth_pool=pool,
    )
    messages = [
        Message(role=MessageRole.SYSTEM, content="system"),
        Message(role=MessageRole.USER, content="hi"),
    ]

    def fake_post_sse(_path, _payload, extra_headers=None, **_kwargs):  # noqa: ANN001
        del extra_headers, _kwargs
        yield {
            "type": "response.completed",
            "response": {"id": "response-1", "output": [], "usage": {}},
        }

    monkeypatch.setattr(provider, "_post_sse", fake_post_sse)
    list(
        provider.chat_stream(
            messages,
            model="gpt-5.5",
            client_metadata={"session_id": "session-root"},
            codex_metadata=True,
        )
    )
    assert pick_calls["count"] == 1


def test_provider_stream_rate_limit_opens_inside_failover_and_repins(
    make_jwt, tmp_path, monkeypatch
):
    from codex_as_api.messages import Message, MessageRole
    from codex_as_api.provider import ChatGPTOAuthProvider

    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    opened_accounts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            account = self.headers["ChatGPT-Account-Id"]
            opened_accounts.append(account)
            if account == "acc-a":
                encoded = b"rate limited"
                self.send_response(429)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            encoded = (
                b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
                b'data: {"type":"response.completed","response":{"id":"resp-2","usage":{}}}\n\n'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    provider = ChatGPTOAuthProvider(
        base_url=f"http://{host}:{port}",
        auth_json_paths=[str(first), str(second)],
        auth_pool=pool,
        timeout=2,
    )
    success_paths: list[pathlib.Path] = []
    original_mark_success = pool.mark_success

    def record_success(path):
        success_paths.append(pathlib.Path(path))
        original_mark_success(path)

    monkeypatch.setattr(pool, "mark_success", record_success)
    try:
        events = list(
            provider.chat_stream(
                [
                    Message(role=MessageRole.SYSTEM, content="system"),
                    Message(role=MessageRole.USER, content="hello"),
                ],
                model="gpt-5.5",
                prompt_cache_key="conversation-stream",
            )
        )
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert opened_accounts == ["acc-a", "acc-b"]
    assert success_paths == [second]
    assert any(event.get("text") == "ok" for event in events)
    assert pool.pick("conversation-stream") == second
    assert next(item for item in pool.snapshot() if item["id"] == "account-1")["cooling_down"] is True


def test_provider_sse_401_refreshes_before_retry(auth_json_factory, monkeypatch):
    from codex_as_api.provider import ChatGPTOAuthProvider

    auth_path = auth_json_factory()
    provider = ChatGPTOAuthProvider(auth_json_path=str(auth_path))
    calls = 0
    refreshes = 0

    class Response:
        def close(self):
            return None

        def readline(self):
            return b""

    def fake_urlopen(_request, timeout=None):
        nonlocal calls
        del timeout
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(
                "https://example.test/responses",
                401,
                "unauthorized",
                {},
                io.BytesIO(b"expired"),
            )
        return Response()

    def fake_refresh(_token):
        nonlocal refreshes
        refreshes += 1

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("codex_as_api.provider.refresh_after_unauthorized", fake_refresh)

    assert list(provider._request_sse("/responses", {})) == []  # noqa: SLF001
    assert calls == 2
    assert refreshes == 1


@pytest.mark.parametrize("stream", [False, True])
def test_provider_401_refresh_then_failover_repins(
    make_jwt, tmp_path, monkeypatch, stream
):
    from codex_as_api.observability import METRICS
    from codex_as_api.provider import ChatGPTOAuthProvider

    METRICS.reset()
    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    provider = ChatGPTOAuthProvider(
        auth_json_paths=[str(first), str(second)],
        auth_pool=pool,
    )
    opened_accounts: list[str] = []
    refreshes: list[str] = []

    class Response:
        def __init__(self, body: bytes):
            self._body = io.BytesIO(body)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def close(self):
            return None

        def read(self):
            return self._body.read()

        def readline(self):
            return self._body.readline()

    def fake_urlopen(request, timeout=None):
        del timeout
        account = request.headers["Chatgpt-account-id"]
        opened_accounts.append(account)
        if account == "acc-a":
            raise urllib.error.HTTPError(
                request.full_url,
                401,
                "unauthorized",
                {},
                io.BytesIO(b"expired"),
            )
        body = (
            b'data: {"type":"response.completed","response":{"id":"resp-ok"}}\n\n'
            if stream
            else b'{"output":[]}'
        )
        return Response(body)

    def fake_refresh(token):
        refreshes.append(token.account_id)
        return token

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("codex_as_api.provider.refresh_after_unauthorized", fake_refresh)
    pool.repin("conversation-401", first)
    payload = {
        "prompt_cache_key": "conversation-401",
        "__codex_request_auth_context__": {
            "auth_path": str(first),
            "conversation_key": "conversation-401",
        },
    }

    if stream:
        result = list(provider._request_sse("/responses", payload))  # noqa: SLF001
        assert result[-1]["type"] == "response.completed"
    else:
        assert provider._request_json("/responses/compact", payload) == b'{"output":[]}'  # noqa: SLF001

    assert opened_accounts == ["acc-a", "acc-a", "acc-b"]
    assert refreshes == ["acc-a"]
    assert pool.pick("conversation-401") == second
    metrics = METRICS.render(
        model="gpt-5.5",
        reasoning_effort=None,
        context_window=200_000,
        auto_compact_token_limit=160_000,
        accounts=pool.snapshot(),
        pin_count=pool.pin_count(),
        pin_ttl_seconds=pool.pin_ttl_seconds(),
    )
    assert "codex_as_api_upstream_attempts_total 3" in metrics
    assert 'codex_as_api_upstream_errors_total{kind="unauthorized"} 2' in metrics
    assert "codex_as_api_failovers_total 1" in metrics
    assert "codex_as_api_refresh_successes_total 1" in metrics
    assert "codex_as_api_repins_total 1" in metrics


def test_provider_401_traverses_three_accounts(make_jwt, tmp_path, monkeypatch):
    from codex_as_api.provider import ChatGPTOAuthProvider

    first, second, third = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b", "acc-c"])
    pool = AuthPool([first, second, third])
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    provider = ChatGPTOAuthProvider(
        auth_json_paths=[str(first), str(second), str(third)],
        auth_pool=pool,
    )
    opened_accounts: list[str] = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"output":[]}'

    def fake_urlopen(request, timeout=None):
        del timeout
        account = request.headers["Chatgpt-account-id"]
        opened_accounts.append(account)
        if account != "acc-c":
            raise urllib.error.HTTPError(
                request.full_url,
                401,
                "unauthorized",
                {},
                io.BytesIO(b"expired"),
            )
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("codex_as_api.provider.refresh_after_unauthorized", lambda token: token)

    assert provider._request_json("/responses/compact", {}) == b'{"output":[]}'  # noqa: SLF001
    assert opened_accounts == ["acc-a", "acc-a", "acc-b", "acc-b", "acc-c"]


def test_provider_all_accounts_401_each_get_initial_and_refresh_attempt(
    make_jwt, tmp_path, monkeypatch
):
    from codex_as_api.provider import ChatGPTOAuthProvider

    paths = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b", "acc-c"])
    pool = AuthPool(paths)
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    provider = ChatGPTOAuthProvider(
        auth_json_paths=[str(path) for path in paths],
        auth_pool=pool,
    )
    opened_accounts: list[str] = []

    def fake_urlopen(request, timeout=None):
        del timeout
        opened_accounts.append(request.headers["Chatgpt-account-id"])
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "unauthorized",
            {},
            io.BytesIO(b"expired"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("codex_as_api.provider.refresh_after_unauthorized", lambda token: token)

    with pytest.raises(ChatGPTOAuthUpstreamError) as raised:
        provider._request_json("/responses/compact", {})  # noqa: SLF001

    assert raised.value.status == 401
    assert opened_accounts == ["acc-a", "acc-a", "acc-b", "acc-b", "acc-c", "acc-c"]


@pytest.mark.parametrize("status", [429, 529])
def test_provider_rate_limit_traverses_all_remaining_accounts(
    make_jwt, tmp_path, monkeypatch, status
):
    from codex_as_api.provider import ChatGPTOAuthProvider

    paths = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b", "acc-c"])
    pool = AuthPool(paths)
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    provider = ChatGPTOAuthProvider(
        auth_json_paths=[str(path) for path in paths],
        auth_pool=pool,
    )
    opened_accounts: list[str] = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"output":[]}'

    def fake_urlopen(request, timeout=None):
        del timeout
        account = request.headers["Chatgpt-account-id"]
        opened_accounts.append(account)
        if account != "acc-c":
            raise urllib.error.HTTPError(
                request.full_url,
                status,
                "limited",
                {},
                io.BytesIO(b"limited"),
            )
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert provider._request_json("/responses/compact", {}) == b'{"output":[]}'  # noqa: SLF001
    assert opened_accounts == ["acc-a", "acc-b", "acc-c"]


@pytest.mark.parametrize("failure", [400, 500, "network"])
def test_provider_json_does_not_failover_or_repin_arbitrary_errors(
    make_jwt, tmp_path, monkeypatch, failure
):
    from codex_as_api.provider import ChatGPTOAuthProvider

    first, second = _write_pool_auth(make_jwt, tmp_path, ["acc-a", "acc-b"])
    pool = AuthPool([first, second])
    monkeypatch.setattr("codex_as_api.auth_pool.random.choice", lambda items: items[0])
    provider = ChatGPTOAuthProvider(
        auth_json_paths=[str(first), str(second)],
        auth_pool=pool,
    )
    opened_accounts: list[str] = []

    def fake_urlopen(request, timeout=None):
        del timeout
        opened_accounts.append(request.headers["Chatgpt-account-id"])
        if failure == "network":
            raise OSError("network down")
        raise urllib.error.HTTPError(
            request.full_url,
            failure,
            "failed",
            {},
            io.BytesIO(b"failed"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    pool.repin("conversation-json", first)
    payload = {
        "prompt_cache_key": "conversation-json",
        "__codex_request_auth_context__": {
            "auth_path": str(first),
            "conversation_key": "conversation-json",
        },
    }

    expected = ChatGPTOAuthUpstreamError if isinstance(failure, int) else RuntimeError
    with pytest.raises(expected):
        provider._request_json("/responses/compact", payload)  # noqa: SLF001

    assert opened_accounts == ["acc-a"]
    assert pool.pick("conversation-json") == first


def test_server_and_provider_share_auth_pool(monkeypatch, auth_json_factory, tmp_path, make_jwt):
    import codex_as_api.server as server_mod

    first = auth_json_factory(account_id="acc-1")
    second = tmp_path / "auth-two.json"
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "acc-2"}}
    second.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": make_jwt({"exp": 9999999999, **claims}),
                    "refresh_token": "refresh-2",
                    "id_token": make_jwt(claims),
                }
            }
        )
    )
    monkeypatch.setattr(server_mod, "resolve_auth_paths", lambda: [first, second])
    server_mod._auth_pool = None
    server_mod._provider = None
    pool = server_mod._get_auth_pool()
    provider = server_mod._get_provider()
    assert provider._auth_pool is pool
