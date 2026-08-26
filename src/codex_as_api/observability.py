from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any

from . import __version__


def _escape_label(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(**labels: object) -> str:
    if not labels:
        return ""
    rendered = ",".join(f'{key}="{_escape_label(value)}"' for key, value in sorted(labels.items()))
    return "{" + rendered + "}"


_PUBLIC_ACCOUNT_KEYS = (
    "id",
    "available",
    "cooling_down",
    "cooldown_remaining_seconds",
    "last_error_class",
    "last_error_status",
)


def _public_account(account: dict[str, object]) -> dict[str, object]:
    return {key: account.get(key) for key in _PUBLIC_ACCOUNT_KEYS}


class MetricsRegistry:
    """Small thread-safe Prometheus registry with bounded label sets."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started_at = time.time()
        self._requests: Counter[tuple[str, str]] = Counter()
        self._upstream_attempts = 0
        self._upstream_successes = 0
        self._upstream_errors: Counter[str] = Counter()
        self._failovers = 0
        self._refresh_attempts = 0
        self._refresh_successes = 0
        self._refresh_errors = 0
        self._repins = 0
        self._health_reachable = False
        self._health_latency_seconds = 0.0
        self._health_last_probe_at: float | None = None
        self._health_last_success_at: float | None = None
        self._background_enabled = False
        self._background_running = False
        self._background_last_run_at: float | None = None
        self._background_last_success_at: float | None = None
        self._background_errors = 0
        self._background_accounts_ok = 0
        self._background_accounts_failed = 0

    def reset(self) -> None:
        with self._lock:
            self.__init__()

    def record_request(self, route: str, status: int) -> None:
        with self._lock:
            self._requests[(route, str(status))] += 1

    def record_upstream_attempt(self) -> None:
        with self._lock:
            self._upstream_attempts += 1

    def record_upstream_success(self) -> None:
        with self._lock:
            self._upstream_successes += 1

    def record_upstream_error(self, kind: str) -> None:
        with self._lock:
            self._upstream_errors[kind] += 1

    def record_failover(self) -> None:
        with self._lock:
            self._failovers += 1

    def record_refresh(self, *, success: bool) -> None:
        with self._lock:
            self._refresh_attempts += 1
            if success:
                self._refresh_successes += 1
            else:
                self._refresh_errors += 1

    def record_repin(self) -> None:
        with self._lock:
            self._repins += 1

    def record_health_probe(self, *, reachable: bool, latency_seconds: float) -> None:
        now = time.time()
        with self._lock:
            self._health_reachable = reachable
            self._health_latency_seconds = max(0.0, latency_seconds)
            self._health_last_probe_at = now
            if reachable:
                self._health_last_success_at = now

    def configure_background_refresh(self, *, enabled: bool, running: bool) -> None:
        with self._lock:
            self._background_enabled = enabled
            self._background_running = running

    def record_background_refresh(self, *, succeeded: int, failed: int) -> None:
        now = time.time()
        with self._lock:
            self._background_last_run_at = now
            self._background_accounts_ok = succeeded
            self._background_accounts_failed = failed
            self._background_errors += failed
            if failed == 0:
                self._background_last_success_at = now

    def snapshot(
        self,
        *,
        model: str,
        reasoning_effort: str | None,
        context_window: int,
        auto_compact_token_limit: int,
        accounts: list[dict[str, object]],
        pin_count: int,
        pin_ttl_seconds: float,
        inbound_auth_enabled: bool = False,
        rate_limit_cooldown_seconds: float = 0.0,
        failure_cooldown_seconds: float = 0.0,
        refresh_interval_seconds: int = 0,
        health_cache_ttl_seconds: int = 0,
        health_probe_timeout_seconds: int = 0,
        health_ping_ttl_seconds: int = 0,
        health_pings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            requests = dict(self._requests)
            upstream_errors = dict(self._upstream_errors)
            values: dict[str, Any] = {
                "started_at": self._started_at,
                "upstream_attempts": self._upstream_attempts,
                "upstream_successes": self._upstream_successes,
                "failovers": self._failovers,
                "refresh_attempts": self._refresh_attempts,
                "refresh_successes": self._refresh_successes,
                "refresh_errors": self._refresh_errors,
                "repins": self._repins,
                "health_reachable": self._health_reachable,
                "health_latency": self._health_latency_seconds,
                "health_last_probe_at": self._health_last_probe_at,
                "health_last_success_at": self._health_last_success_at,
                "background_enabled": self._background_enabled,
                "background_running": self._background_running,
                "background_last_run_at": self._background_last_run_at,
                "background_last_success_at": self._background_last_success_at,
                "background_errors": self._background_errors,
                "background_accounts_ok": self._background_accounts_ok,
                "background_accounts_failed": self._background_accounts_failed,
            }
        sanitized_accounts = [_public_account(account) for account in accounts]
        return {
            "now": now,
            "requests": requests,
            "upstream_errors": upstream_errors,
            "values": values,
            "version": __version__,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "context_window": context_window,
            "auto_compact_token_limit": auto_compact_token_limit,
            "accounts": sanitized_accounts,
            "pin_count": pin_count,
            "pin_ttl_seconds": pin_ttl_seconds,
            "inbound_auth_enabled": inbound_auth_enabled,
            "rate_limit_cooldown_seconds": rate_limit_cooldown_seconds,
            "failure_cooldown_seconds": failure_cooldown_seconds,
            "refresh_interval_seconds": refresh_interval_seconds,
            "health_cache_ttl_seconds": health_cache_ttl_seconds,
            "health_probe_timeout_seconds": health_probe_timeout_seconds,
            "health_ping_ttl_seconds": health_ping_ttl_seconds,
            "health_pings": health_pings or {},
        }

    def render(self, **kwargs: Any) -> str:
        data = self.snapshot(**kwargs)
        now = data["now"]
        values = data["values"]
        requests = data["requests"]
        upstream_errors = data["upstream_errors"]
        accounts = data["accounts"]
        ping_state = data["health_pings"]
        lines = [
            "# HELP codex_as_api_build_info Build and effective runtime configuration.",
            "# TYPE codex_as_api_build_info gauge",
            "codex_as_api_build_info"
            + _labels(
                version=data["version"],
                model=data["model"],
                reasoning_effort=data["reasoning_effort"] or "none",
            )
            + " 1",
            "# HELP codex_as_api_uptime_seconds Process uptime in seconds.",
            "# TYPE codex_as_api_uptime_seconds gauge",
            f"codex_as_api_uptime_seconds {max(0.0, now - values['started_at']):.3f}",
            f"codex_as_api_inbound_auth_enabled {int(bool(data['inbound_auth_enabled']))}",
            f"codex_as_api_context_window_tokens {data['context_window']}",
            f"codex_as_api_auto_compact_token_limit_tokens {data['auto_compact_token_limit']}",
            f"codex_as_api_accounts_configured {len(accounts)}",
            f"codex_as_api_accounts_total {int(ping_state.get('accounts_total') or len(accounts))}",
            f"codex_as_api_accounts_live {int(ping_state.get('accounts_live') or 0)}",
            f"codex_as_api_accounts_available {sum(bool(account.get('available')) for account in accounts)}",
            f"codex_as_api_accounts_cooling_down {sum(bool(account.get('cooling_down')) for account in accounts)}",
        ]
        for account in accounts:
            account_id = str(account.get("id") or "account-unknown")
            error_class = account.get("last_error_class") or "none"
            error_status = account.get("last_error_status")
            lines.extend(
                [
                    f"codex_as_api_account_available{_labels(account=account_id)} "
                    f"{int(bool(account.get('available')))}",
                    f"codex_as_api_account_cooling_down{_labels(account=account_id)} "
                    f"{int(bool(account.get('cooling_down')))}",
                    f"codex_as_api_account_cooldown_remaining_seconds{_labels(account=account_id)} "
                    f"{float(account.get('cooldown_remaining_seconds') or 0.0):.3f}",
                    f"codex_as_api_account_last_error_info{_labels(account=account_id, kind=error_class)} 1",
                    f"codex_as_api_account_last_error_status{_labels(account=account_id)} "
                    f"{int(error_status) if isinstance(error_status, int) else 0}",
                ]
            )
        lines.extend(
            [
                f"codex_as_api_sticky_pins {data['pin_count']}",
                f"codex_as_api_pin_ttl_seconds {data['pin_ttl_seconds']:.3f}",
                f"codex_as_api_rate_limit_cooldown_seconds {data['rate_limit_cooldown_seconds']:.3f}",
                f"codex_as_api_failure_cooldown_seconds {data['failure_cooldown_seconds']:.3f}",
                f"codex_as_api_refresh_interval_seconds {data['refresh_interval_seconds']}",
                f"codex_as_api_health_cache_ttl_seconds {data['health_cache_ttl_seconds']}",
                f"codex_as_api_health_probe_timeout_seconds {data['health_probe_timeout_seconds']}",
                f"codex_as_api_health_ping_ttl_seconds {data['health_ping_ttl_seconds']}",
                "# TYPE codex_as_api_http_requests_total counter",
            ]
        )
        for (route, status), count in sorted(requests.items()):
            lines.append(f"codex_as_api_http_requests_total{_labels(route=route, status=status)} {count}")
        lines.extend(
            [
                f"codex_as_api_upstream_attempts_total {values['upstream_attempts']}",
                f"codex_as_api_upstream_successes_total {values['upstream_successes']}",
            ]
        )
        for kind in ("unauthorized", "rate_limited", "http", "network"):
            lines.append(
                f"codex_as_api_upstream_errors_total{_labels(kind=kind)} {upstream_errors.get(kind, 0)}"
            )
        lines.extend(
            [
                f"codex_as_api_failovers_total {values['failovers']}",
                f"codex_as_api_refresh_attempts_total {values['refresh_attempts']}",
                f"codex_as_api_refresh_successes_total {values['refresh_successes']}",
                f"codex_as_api_refresh_errors_total {values['refresh_errors']}",
                f"codex_as_api_repins_total {values['repins']}",
                f"codex_as_api_health_probe_reachable {int(values['health_reachable'])}",
                f"codex_as_api_health_probe_latency_seconds {values['health_latency']:.6f}",
                "codex_as_api_health_last_probe_age_seconds "
                + (
                    f"{max(0.0, now - values['health_last_probe_at']):.3f}"
                    if values["health_last_probe_at"] is not None
                    else "-1"
                ),
                "codex_as_api_health_last_success_age_seconds "
                + (
                    f"{max(0.0, now - values['health_last_success_at']):.3f}"
                    if values["health_last_success_at"] is not None
                    else "-1"
                ),
                "codex_as_api_health_last_success_timestamp_seconds "
                + (
                    f"{values['health_last_success_at']:.3f}"
                    if values["health_last_success_at"] is not None
                    else "0"
                ),
            ]
        )
        last_pinged = ping_state.get("last_pinged_account")
        last_status = ping_state.get("last_status")
        last_200_age = ping_state.get("last_200_age_seconds")
        lines.extend(
            [
                "codex_as_api_health_last_pinged_account_info"
                + (_labels(account=last_pinged) if last_pinged else "")
                + (" 1" if last_pinged else " 0"),
                "codex_as_api_health_last_ping_status "
                + (str(int(last_status)) if isinstance(last_status, int) else "0"),
                "codex_as_api_health_last_200_age_seconds "
                + (f"{float(last_200_age):.3f}" if last_200_age is not None else "-1"),
            ]
        )
        for ping in ping_state.get("accounts") or []:
            account_id = str(ping.get("id") or "account-unknown")
            ping_status = ping.get("last_status")
            lines.extend(
                [
                    f"codex_as_api_health_ping_ok{_labels(account=account_id)} "
                    f"{int(bool(ping.get('last_ok')))}",
                    f"codex_as_api_health_ping_last_status{_labels(account=account_id)} "
                    f"{int(ping_status) if isinstance(ping_status, int) else 0}",
                    f"codex_as_api_health_ping_last_age_seconds{_labels(account=account_id)} "
                    f"{float(ping.get('last_ping_age_seconds') or 0.0):.3f}",
                    f"codex_as_api_health_ping_next_eligible_seconds{_labels(account=account_id)} "
                    f"{float(ping.get('next_eligible_in_seconds') or 0.0):.3f}",
                ]
            )
        lines.extend(
            [
                f"codex_as_api_background_refresh_enabled {int(values['background_enabled'])}",
                f"codex_as_api_background_refresh_running {int(values['background_running'])}",
                f"codex_as_api_background_refresh_errors_total {values['background_errors']}",
                f"codex_as_api_background_refresh_accounts_succeeded {values['background_accounts_ok']}",
                f"codex_as_api_background_refresh_accounts_failed {values['background_accounts_failed']}",
                "codex_as_api_background_refresh_last_run_age_seconds "
                + (
                    f"{max(0.0, now - values['background_last_run_at']):.3f}"
                    if values["background_last_run_at"] is not None
                    else "-1"
                ),
                "codex_as_api_background_refresh_last_success_age_seconds "
                + (
                    f"{max(0.0, now - values['background_last_success_at']):.3f}"
                    if values["background_last_success_at"] is not None
                    else "-1"
                ),
            ]
        )
        return "\n".join(lines) + "\n"

    def render_json(self, **kwargs: Any) -> dict[str, Any]:
        data = self.snapshot(**kwargs)
        now = data["now"]
        values = data["values"]
        requests = [
            {"route": route, "status": int(status), "count": count}
            for (route, status), count in sorted(data["requests"].items())
        ]
        return {
            "version": data["version"],
            "uptime_seconds": max(0.0, now - values["started_at"]),
            "inbound_auth_enabled": bool(data["inbound_auth_enabled"]),
            "model": data["model"],
            "reasoning_effort": data["reasoning_effort"],
            "context_window": data["context_window"],
            "auto_compact_token_limit": data["auto_compact_token_limit"],
            "accounts_configured": len(data["accounts"]),
            "accounts_total": int(data["health_pings"].get("accounts_total") or len(data["accounts"])),
            "accounts_live": int(data["health_pings"].get("accounts_live") or 0),
            "accounts_available": sum(bool(account.get("available")) for account in data["accounts"]),
            "accounts_cooling_down": sum(bool(account.get("cooling_down")) for account in data["accounts"]),
            "accounts": data["accounts"],
            "sticky_pins": data["pin_count"],
            "pin_ttl_seconds": data["pin_ttl_seconds"],
            "rate_limit_cooldown_seconds": data["rate_limit_cooldown_seconds"],
            "failure_cooldown_seconds": data["failure_cooldown_seconds"],
            "refresh_interval_seconds": data["refresh_interval_seconds"],
            "health_cache_ttl_seconds": data["health_cache_ttl_seconds"],
            "health_probe_timeout_seconds": data["health_probe_timeout_seconds"],
            "health_ping_ttl_seconds": data["health_ping_ttl_seconds"],
            "http_requests": requests,
            "upstream": {
                "attempts": values["upstream_attempts"],
                "successes": values["upstream_successes"],
                "errors": {
                    kind: data["upstream_errors"].get(kind, 0)
                    for kind in ("unauthorized", "rate_limited", "http", "network")
                },
                "failovers": values["failovers"],
                "refresh_attempts": values["refresh_attempts"],
                "refresh_successes": values["refresh_successes"],
                "refresh_errors": values["refresh_errors"],
                "repins": values["repins"],
            },
            "health": {
                "reachable": bool(values["health_reachable"]),
                "latency_seconds": values["health_latency"],
                "last_probe_at": values["health_last_probe_at"],
                "last_success_at": values["health_last_success_at"],
                "last_probe_age_seconds": (
                    max(0.0, now - values["health_last_probe_at"])
                    if values["health_last_probe_at"] is not None
                    else None
                ),
                "last_success_age_seconds": (
                    max(0.0, now - values["health_last_success_at"])
                    if values["health_last_success_at"] is not None
                    else None
                ),
                "ping_ttl_seconds": data["health_ping_ttl_seconds"],
                "accounts_total": data["health_pings"].get("accounts_total"),
                "accounts_live": data["health_pings"].get("accounts_live"),
                "last_pinged_account": data["health_pings"].get("last_pinged_account"),
                "last_status": data["health_pings"].get("last_status"),
                "last_200_age_seconds": data["health_pings"].get("last_200_age_seconds"),
                "accounts": data["health_pings"].get("accounts") or [],
            },
            "background_refresh": {
                "enabled": bool(values["background_enabled"]),
                "running": bool(values["background_running"]),
                "errors": values["background_errors"],
                "accounts_succeeded": values["background_accounts_ok"],
                "accounts_failed": values["background_accounts_failed"],
                "last_run_at": values["background_last_run_at"],
                "last_success_at": values["background_last_success_at"],
            },
        }


METRICS = MetricsRegistry()
