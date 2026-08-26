from __future__ import annotations

import os
import pathlib
import random
import threading
import time

from .auth import (
    ChatGPTOAuthMissingError,
    ChatGPTOAuthUpstreamError,
    is_auth_locally_available,
    refresh_all,
)

FAILURE_COOLDOWN_SECONDS = 60.0
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 900
DEFAULT_PIN_TTL_SECONDS = 7200
PIN_PURGE_THRESHOLD = 4096


def _rate_limit_cooldown_seconds() -> float:
    value = os.environ.get("CODEX_AS_API_RATE_LIMIT_COOLDOWN")
    if value is not None and value.isdigit():
        return float(int(value))
    return float(DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS)


def _pin_ttl_seconds() -> float:
    value = os.environ.get("CODEX_AS_API_PIN_TTL")
    if value is not None and value.isdigit():
        return float(int(value))
    return float(DEFAULT_PIN_TTL_SECONDS)


def _classify_account_error(err: str | BaseException | None) -> tuple[str | None, int | None]:
    if isinstance(err, ChatGPTOAuthUpstreamError):
        status = err.status if 100 <= err.status <= 599 else None
        if err.status == 401:
            return "unauthorized", status
        if err.status in (429, 529):
            return "rate_limited", status
        return "http", status
    if err is None:
        return None, None
    if isinstance(err, (OSError, TimeoutError)):
        return "network", None
    if isinstance(err, str):
        if "429" in err or "529" in err:
            return "rate_limited", None
        if "401" in err:
            return "unauthorized", None
        return "error", None
    return "error", None


def _latest_account_error(
    failed_at: tuple[float, str | None, int | None] | None,
    rate_limited_at: tuple[float, str | None, int | None] | None,
) -> tuple[str | None, int | None]:
    candidates = [item for item in (failed_at, rate_limited_at) if item is not None]
    if not candidates:
        return None, None
    latest = max(candidates, key=lambda item: item[0])
    return latest[1], latest[2]


class AuthPool:
    def __init__(self, paths: list[pathlib.Path]) -> None:
        if not paths:
            raise ChatGPTOAuthMissingError("ChatGPT OAuth auth pool requires at least one auth path")
        self._paths = [path.expanduser() for path in paths]
        self._lock = threading.RLock()
        self._failures: dict[pathlib.Path, tuple[float, str | None, int | None]] = {}
        self._rate_limits: dict[pathlib.Path, tuple[float, str | None, int | None]] = {}
        self._pins: dict[str, tuple[pathlib.Path, float]] = {}

    @property
    def paths(self) -> list[pathlib.Path]:
        return list(self._paths)

    def pick(self, conversation_key: str | None = None) -> pathlib.Path:
        with self._lock:
            normalized_key = self._normalize_conversation_key(conversation_key)
            if normalized_key is not None:
                ttl = _pin_ttl_seconds()
                if ttl > 0:
                    now = time.monotonic()
                    pinned_entry = self._pins.get(normalized_key)
                    if pinned_entry is not None:
                        pinned_path, last_access = pinned_entry
                        if now - last_access < ttl and self._is_available_unlocked(pinned_path):
                            self._pins[normalized_key] = (pinned_path, now)
                            return pinned_path
                        if now - last_access >= ttl:
                            del self._pins[normalized_key]
                    path = self._pick_random_unlocked()
                    self._repin_unlocked(normalized_key, path)
                    return path
                return self._pick_random_unlocked()
            return self._pick_random_unlocked()

    def repin(self, conversation_key: str | None, path: pathlib.Path | str) -> None:
        resolved = pathlib.Path(path).expanduser()
        with self._lock:
            normalized_key = self._normalize_conversation_key(conversation_key)
            if normalized_key is None:
                return
            self._repin_unlocked(normalized_key, resolved)

    def next_available(self, excluded: set[pathlib.Path | str]) -> pathlib.Path | None:
        excluded_paths = {pathlib.Path(path).expanduser() for path in excluded}
        with self._lock:
            available = [
                path
                for path in self._paths
                if path not in excluded_paths and self._is_available_unlocked(path)
            ]
            return random.choice(available) if available else None

    def mark_failure(self, path: pathlib.Path | str, err: str | BaseException | None) -> None:
        resolved = pathlib.Path(path).expanduser()
        error_class, error_status = _classify_account_error(err)
        with self._lock:
            self._failures[resolved] = (time.monotonic(), error_class, error_status)

    def mark_rate_limited(self, path: pathlib.Path | str, err: str | BaseException | None) -> None:
        resolved = pathlib.Path(path).expanduser()
        error_class, error_status = _classify_account_error(err)
        with self._lock:
            self._rate_limits[resolved] = (time.monotonic(), error_class, error_status)

    def first_available_path(self) -> pathlib.Path | None:
        available = self.available_paths()
        return available[0] if available else None

    def available_paths(self) -> list[pathlib.Path]:
        with self._lock:
            return [path for path in self._paths if self._is_available_unlocked(path)]

    def account_id(self, path: pathlib.Path | str) -> str:
        resolved = pathlib.Path(path).expanduser()
        for index, candidate in enumerate(self._paths):
            if candidate == resolved:
                return f"account-{index + 1}"
        return "account-unknown"

    def mark_success(self, path: pathlib.Path | str) -> None:
        resolved = pathlib.Path(path).expanduser()
        with self._lock:
            self._failures.pop(resolved, None)

    def refresh_all(self) -> list[tuple[pathlib.Path, bool, str | None]]:
        return refresh_all(self._paths)

    def snapshot(self) -> list[dict[str, object]]:
        with self._lock:
            paths = list(self._paths)
            failures = dict(self._failures)
            rate_limits = dict(self._rate_limits)
        accounts: list[dict[str, object]] = []
        for index, path in enumerate(paths):
            failed_at = failures.get(path)
            rate_limited_at = rate_limits.get(path)
            cooling_down = self._cooling_down(path, failed_at, rate_limited_at)
            last_error_class, last_error_status = _latest_account_error(failed_at, rate_limited_at)
            if failed_at is not None:
                available = self._availability_with_failure(path, failed_at)
            elif rate_limited_at is not None:
                available = self._availability_with_rate_limit(path, rate_limited_at)
            else:
                available = is_auth_locally_available(path)
            accounts.append(
                {
                    "id": f"account-{index + 1}",
                    "available": available,
                    "cooling_down": cooling_down,
                    "cooldown_remaining_seconds": self._cooldown_remaining(
                        failed_at,
                        rate_limited_at,
                    ),
                    "last_error_class": last_error_class,
                    "last_error_status": last_error_status,
                }
            )
        return accounts

    def any_available(self) -> bool:
        return any(entry["available"] for entry in self.snapshot())

    def pin_count(self) -> int:
        with self._lock:
            now = time.monotonic()
            ttl = _pin_ttl_seconds()
            if ttl <= 0:
                return 0
            expired = [key for key, (_, last_access) in self._pins.items() if now - last_access >= ttl]
            for key in expired:
                del self._pins[key]
            return len(self._pins)

    def pin_ttl_seconds(self) -> float:
        return _pin_ttl_seconds()

    def rate_limit_cooldown_seconds(self) -> float:
        return _rate_limit_cooldown_seconds()

    def failure_cooldown_seconds(self) -> float:
        return FAILURE_COOLDOWN_SECONDS

    def _normalize_conversation_key(self, conversation_key: str | None) -> str | None:
        if not isinstance(conversation_key, str):
            return None
        normalized = conversation_key.strip()
        return normalized or None

    def _repin_unlocked(self, conversation_key: str, path: pathlib.Path) -> None:
        if _pin_ttl_seconds() <= 0:
            return
        now = time.monotonic()
        self._pins[conversation_key] = (path, now)
        self._maybe_purge_pins_unlocked(now)

    def _maybe_purge_pins_unlocked(self, now: float) -> None:
        if len(self._pins) <= PIN_PURGE_THRESHOLD:
            return
        ttl = _pin_ttl_seconds()
        if ttl > 0:
            expired_keys = [
                key for key, (_, last_access) in self._pins.items() if now - last_access >= ttl
            ]
            for key in expired_keys:
                del self._pins[key]
        if len(self._pins) <= PIN_PURGE_THRESHOLD:
            return
        sorted_keys = sorted(self._pins, key=lambda key: self._pins[key][1])
        while len(self._pins) > PIN_PURGE_THRESHOLD:
            del self._pins[sorted_keys.pop(0)]

    def _pick_random_unlocked(self) -> pathlib.Path:
        if not self._paths:
            raise ChatGPTOAuthMissingError("ChatGPT OAuth auth pool has no configured paths")
        healthy = [path for path in self._paths if self._is_available_unlocked(path)]
        if healthy:
            return random.choice(healthy)
        return random.choice(self._paths)

    def _cooling_down(
        self,
        path: pathlib.Path,
        failed_at: tuple[float, str | None, int | None] | None,
        rate_limited_at: tuple[float, str | None, int | None] | None,
    ) -> bool:
        now = time.monotonic()
        if failed_at is not None and now - failed_at[0] < FAILURE_COOLDOWN_SECONDS:
            return True
        if rate_limited_at is not None:
            cooldown = _rate_limit_cooldown_seconds()
            if cooldown > 0 and now - rate_limited_at[0] < cooldown:
                return True
        return False

    def _cooldown_remaining(
        self,
        failed_at: tuple[float, str | None, int | None] | None,
        rate_limited_at: tuple[float, str | None, int | None] | None,
    ) -> float:
        now = time.monotonic()
        remaining = 0.0
        if failed_at is not None:
            remaining = max(remaining, FAILURE_COOLDOWN_SECONDS - (now - failed_at[0]))
        if rate_limited_at is not None:
            cooldown = _rate_limit_cooldown_seconds()
            if cooldown > 0:
                remaining = max(remaining, cooldown - (now - rate_limited_at[0]))
        return max(0.0, remaining)

    def _availability_with_failure(
        self,
        path: pathlib.Path,
        failed_at: tuple[float, str | None, int | None],
    ) -> bool:
        if time.monotonic() - failed_at[0] >= FAILURE_COOLDOWN_SECONDS:
            return is_auth_locally_available(path)
        return False

    def _availability_with_rate_limit(
        self,
        path: pathlib.Path,
        rate_limited_at: tuple[float, str | None, int | None],
    ) -> bool:
        cooldown = _rate_limit_cooldown_seconds()
        if cooldown <= 0:
            return is_auth_locally_available(path)
        if time.monotonic() - rate_limited_at[0] >= cooldown:
            return is_auth_locally_available(path)
        return False

    def _is_available_unlocked(self, path: pathlib.Path) -> bool:
        failed_at = self._failures.get(path)
        if failed_at is not None:
            if time.monotonic() - failed_at[0] < FAILURE_COOLDOWN_SECONDS:
                return False
            self._failures.pop(path, None)
        rate_limited_at = self._rate_limits.get(path)
        if rate_limited_at is not None:
            cooldown = _rate_limit_cooldown_seconds()
            if cooldown > 0 and time.monotonic() - rate_limited_at[0] < cooldown:
                return False
            self._rate_limits.pop(path, None)
        return is_auth_locally_available(path)
