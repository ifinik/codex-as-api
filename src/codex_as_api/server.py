from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import html
import json
import logging
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, cast

from .auth import (
    ChatGPTOAuthError,
    ChatGPTOAuthInvalidRequestError,
    ChatGPTOAuthMissingError,
    ChatGPTOAuthUpstreamError,
    resolve_auth_paths,
    token_for_request,
)
from .auth_pool import AuthPool
from .codex_config import load_codex_config
from .messages import Message, MessageRole, ToolSchema
from .model_capabilities import capability_for_model, load_model_capabilities
from .o200k_tokenizer import count_ordinary
from .observability import METRICS
from .provider import ChatGPTOAuthProvider


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is not None and value.isdigit():
        return int(value)
    return default


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    normalized = value.strip() if value is not None else ""
    return normalized or default


HOST = _env_str("CODEX_AS_API_HOST", "127.0.0.1")
PORT = _env_int("CODEX_AS_API_PORT", 18080)
CODEX_CONFIG = load_codex_config()
MODEL = _env_str("CODEX_AS_API_MODEL", CODEX_CONFIG.model or "gpt-5.5")
AUTH_PATH = os.getenv("CODEX_AS_API_AUTH_PATH")
REFRESH_ALL_INTERVAL_ENV = "CODEX_AS_API_REFRESH_ALL_INTERVAL"
DEFAULT_REFRESH_ALL_INTERVAL = 240
HEALTH_CACHE_TTL_ENV = "CODEX_AS_API_HEALTH_CACHE_TTL"
HEALTH_PING_TTL_ENV = "CODEX_AS_API_HEALTH_PING_TTL"
HEALTH_PROBE_TIMEOUT_ENV = "CODEX_AS_API_HEALTH_PROBE_TIMEOUT"
DEFAULT_HEALTH_CACHE_TTL = 15
DEFAULT_HEALTH_PING_TTL = 300
DEFAULT_HEALTH_PROBE_TIMEOUT = 3
CLAUDE_CODE_SESSION_HEADER = "x-claude-code-session-id"
_CLAUDE_CACHE_KEY_NAMESPACE = "codex-as-api:claude-code-session:"
_ANTHROPIC_CACHE_CONTROL_TTLS = frozenset({"5m", "1h"})
DEFAULT_CONTEXT_WINDOW = 200_000

_provider: ChatGPTOAuthProvider | None = None
_auth_pool: AuthPool | None = None
_refresh_thread: threading.Thread | None = None
_refresh_stop = threading.Event()
_health_ping_thread: threading.Thread | None = None
_health_ping_stop = threading.Event()
_health_cache_lock = threading.RLock()
_health_cache_checked_at: float | None = None
_health_cache_result = False
_health_pings: dict[str, _HealthPing] = {}
_health_last_pinged_key: str | None = None
_health_rr_index = 0
_logger = logging.getLogger("codex_as_api")


@dataclass
class _HealthPing:
    account_id: str
    ok: bool
    status: int | None
    pinged_at_wall: float
    pinged_at_mono: float


def _get_auth_pool() -> AuthPool:
    global _auth_pool
    if _auth_pool is None:
        paths = resolve_auth_paths()
        _auth_pool = AuthPool(paths)
    return _auth_pool


def _get_provider() -> ChatGPTOAuthProvider:
    global _provider
    if _provider is None:
        paths = resolve_auth_paths()
        pool = _get_auth_pool()
        _provider = ChatGPTOAuthProvider(
            model=MODEL,
            auth_json_path=AUTH_PATH,
            auth_json_paths=[str(path) for path in paths],
            auth_pool=pool if len(paths) > 1 else None,
        )
    return _provider


def _start_background_refresh(interval: int) -> None:
    global _refresh_thread
    if interval <= 0:
        METRICS.configure_background_refresh(enabled=False, running=False)
        return
    if _refresh_thread is not None:
        METRICS.configure_background_refresh(enabled=True, running=_refresh_thread.is_alive())
        return

    pool = _get_auth_pool()
    METRICS.configure_background_refresh(enabled=True, running=True)

    def _loop() -> None:
        while not _refresh_stop.wait(interval):
            results = pool.refresh_all()
            refreshed = sum(1 for _, ok, _ in results if ok)
            METRICS.record_background_refresh(
                succeeded=refreshed,
                failed=len(results) - refreshed,
            )
            _logger.info("refreshed %d/%d accounts", refreshed, len(results))

    _refresh_thread = threading.Thread(target=_loop, name="codex-as-api-refresh", daemon=True)
    _refresh_thread.start()


def _stop_background_refresh() -> None:
    global _refresh_thread
    _refresh_stop.set()
    thread = _refresh_thread
    _refresh_thread = None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    _refresh_stop.clear()
    METRICS.configure_background_refresh(enabled=False, running=False)


def _health_check_interval() -> int:
    return _env_int(HEALTH_CACHE_TTL_ENV, DEFAULT_HEALTH_CACHE_TTL)


def _start_background_health_pings(interval: int) -> None:
    global _health_ping_thread
    if interval <= 0:
        return
    if _health_ping_thread is not None:
        return

    def _loop() -> None:
        while not _health_ping_stop.wait(interval):
            try:
                _background_health_ping_tick()
            except Exception:
                _logger.exception("background health ping failed")

    _health_ping_thread = threading.Thread(target=_loop, name="codex-as-api-health-ping", daemon=True)
    _health_ping_thread.start()


def _stop_background_health_pings() -> None:
    global _health_ping_thread
    _health_ping_stop.set()
    thread = _health_ping_thread
    _health_ping_thread = None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    _health_ping_stop.clear()


def _inbound_auth_enabled() -> bool:
    configured = os.getenv("CODEX_AS_API_API_KEY")
    return configured is not None and bool(configured.strip())


def _health_ping_ttl() -> int:
    return _env_int(HEALTH_PING_TTL_ENV, DEFAULT_HEALTH_PING_TTL)


def _health_path_key(path: pathlib.Path) -> str:
    return str(path.expanduser())


def _health_ping_due(record: _HealthPing | None, *, now_mono: float, ttl: int) -> bool:
    if record is None:
        return True
    if ttl <= 0:
        return True
    return now_mono - record.pinged_at_mono >= ttl


def _select_due_health_path(
    live_paths: list[pathlib.Path],
    *,
    now_mono: float,
    ttl: int,
) -> pathlib.Path | None:
    global _health_rr_index
    due = [
        path
        for path in live_paths
        if _health_ping_due(_health_pings.get(_health_path_key(path)), now_mono=now_mono, ttl=ttl)
    ]
    if not due:
        return None
    start = _health_rr_index % len(live_paths)
    rotated = live_paths[start:] + live_paths[:start]
    for path in rotated:
        if path not in due:
            continue
        _health_rr_index = (live_paths.index(path) + 1) % len(live_paths)
        return path
    return None


def _account_liveness() -> tuple[int, int]:
    pool = _get_auth_pool()
    paths = pool.paths
    available = set(pool.available_paths())
    with _health_cache_lock:
        pings = dict(_health_pings)
    live = 0
    for path in paths:
        record = pings.get(_health_path_key(path))
        if record is None:
            if path in available:
                live += 1
        elif record.ok:
            live += 1
    return len(paths), live


def _health_ping_snapshot() -> dict[str, Any]:
    ttl = _health_ping_ttl()
    now_wall = time.time()
    now_mono = time.monotonic()
    with _health_cache_lock:
        last = _health_pings.get(_health_last_pinged_key) if _health_last_pinged_key else None
        records = list(_health_pings.values())
    accounts: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item.account_id):
        age_mono = max(0.0, now_mono - record.pinged_at_mono)
        accounts.append(
            {
                "id": record.account_id,
                "last_status": record.status,
                "last_ok": record.ok,
                "last_ping_at": record.pinged_at_wall,
                "last_ping_age_seconds": max(0.0, now_wall - record.pinged_at_wall),
                "next_eligible_in_seconds": 0.0 if ttl <= 0 else max(0.0, ttl - age_mono),
            }
        )
    last_200_age: float | None = None
    success_times = [record.pinged_at_wall for record in records if record.ok]
    if success_times:
        last_200_age = max(0.0, now_wall - max(success_times))
    total, live = _account_liveness()
    return {
        "accounts_total": total,
        "accounts_live": live,
        "last_pinged_account": last.account_id if last is not None else None,
        "last_status": last.status if last is not None else None,
        "last_ok": last.ok if last is not None else None,
        "last_200_age_seconds": last_200_age,
        "accounts": accounts,
    }


def _probe_account(path: pathlib.Path) -> tuple[bool, int | None]:
    provider = _get_provider()
    timeout = _env_int(HEALTH_PROBE_TIMEOUT_ENV, DEFAULT_HEALTH_PROBE_TIMEOUT)
    started = time.monotonic()
    status: int | None = None
    reachable = False
    try:
        token = token_for_request(path)
        headers = provider._headers(token, auth_json_path=str(path))
        headers.pop("Content-Type", None)
        request = urllib.request.Request(
            f"{provider.base_url}/responses",
            headers=headers,
            method="HEAD",
        )
        with urllib.request.urlopen(request, timeout=max(1, timeout)) as response:
            status = int(response.getcode() or 0)
            reachable = status == 200
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        reachable = status == 200
    except ChatGPTOAuthError:
        reachable = False
    except (OSError, urllib.error.URLError, TimeoutError):
        reachable = False
    finally:
        METRICS.record_health_probe(
            reachable=reachable,
            latency_seconds=time.monotonic() - started,
        )
    return reachable, status


def _record_health_ping(path: pathlib.Path, ok: bool, status: int | None) -> None:
    global _health_last_pinged_key
    pool = _get_auth_pool()
    key = _health_path_key(path)
    with _health_cache_lock:
        _health_pings[key] = _HealthPing(
            account_id=pool.account_id(path),
            ok=ok,
            status=status,
            pinged_at_wall=time.time(),
            pinged_at_mono=time.monotonic(),
        )
        _health_last_pinged_key = key


def _background_health_ping_tick() -> None:
    ping_ttl = _health_ping_ttl()
    pool = _get_auth_pool()
    live_paths = pool.available_paths()
    if not live_paths:
        return
    with _health_cache_lock:
        due_path = _select_due_health_path(
            live_paths,
            now_mono=time.monotonic(),
            ttl=ping_ttl,
        )
    if due_path is None:
        return
    ok, status = _probe_account(due_path)
    _record_health_ping(due_path, ok, status)


def _cached_health_check() -> bool:
    _, live = _account_liveness()
    return live > 0


def _reset_health_cache() -> None:
    global _health_cache_checked_at, _health_cache_result, _health_last_pinged_key, _health_rr_index
    with _health_cache_lock:
        _health_cache_checked_at = None
        _health_cache_result = False
        _health_pings.clear()
        _health_last_pinged_key = None
        _health_rr_index = 0


def _is_context_window_error(exc: BaseException | str) -> bool:
    return "context window" in str(exc).lower()


def _error_status(exc: BaseException) -> int:
    if isinstance(exc, ChatGPTOAuthUpstreamError):
        return exc.status if 100 <= exc.status <= 599 else 500
    if isinstance(exc, ChatGPTOAuthInvalidRequestError):
        return 400
    if isinstance(exc, ChatGPTOAuthMissingError):
        return 401
    if _is_context_window_error(exc):
        return 400
    return 500


def _anthropic_output_format_from_body(body: dict[str, Any]) -> dict[str, Any] | None:
    output_format = body.get("output_format")
    if output_format is None:
        return None
    if not isinstance(output_format, dict):
        raise ChatGPTOAuthInvalidRequestError("output_format must be an object")
    return cast(dict[str, Any], output_format)


def _anthropic_backend_model(client_model: object) -> str:
    if isinstance(client_model, str) and client_model in load_model_capabilities():
        return client_model
    return MODEL


def _validate_anthropic_context_management(value: object) -> None:
    if value is None:
        return
    if value == {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}:
        return
    raise ChatGPTOAuthInvalidRequestError(
        "context_management is unsupported except for clear_thinking_20251015 with keep='all'"
    )


def _anthropic_service_tier(body: dict[str, Any]) -> str | None:
    service_tier = body.get("service_tier")
    if service_tier is not None and (not isinstance(service_tier, str) or not service_tier.strip()):
        raise ChatGPTOAuthInvalidRequestError("service_tier must be a non-empty string when provided")

    speed = body.get("speed")
    if speed is None:
        return cast(str | None, service_tier)
    if speed not in {"fast", "standard"}:
        raise ChatGPTOAuthInvalidRequestError("speed must be one of: fast, standard")
    speed_tier = "fast" if speed == "fast" else "default"
    equivalent_tiers = {"fast", "priority"} if speed == "fast" else {"default"}
    if service_tier is not None and service_tier not in equivalent_tiers:
        raise ChatGPTOAuthInvalidRequestError("speed conflicts with service_tier")
    return speed_tier


def _validate_anthropic_cache_control(value: object, location: str) -> None:
    if not isinstance(value, dict):
        raise ChatGPTOAuthInvalidRequestError(f"{location}.cache_control must be an object")
    unknown = sorted(set(value) - {"type", "ttl"})
    if unknown:
        raise ChatGPTOAuthInvalidRequestError(
            f"{location}.cache_control contains unsupported fields: {', '.join(unknown)}"
        )
    if value.get("type") != "ephemeral":
        raise ChatGPTOAuthInvalidRequestError(f"{location}.cache_control.type must be 'ephemeral'")
    if "ttl" in value and (
        not isinstance(value["ttl"], str) or value["ttl"] not in _ANTHROPIC_CACHE_CONTROL_TTLS
    ):
        raise ChatGPTOAuthInvalidRequestError(f"{location}.cache_control.ttl must be one of: 5m, 1h")


def _strip_anthropic_content_cache_controls(value: object, location: str) -> None:
    if not isinstance(value, list):
        return
    for index, block in enumerate(value):
        if not isinstance(block, dict):
            continue
        block_location = f"{location}[{index}]"
        if "cache_control" in block:
            _validate_anthropic_cache_control(block["cache_control"], block_location)
            block.pop("cache_control")
        _strip_anthropic_content_cache_controls(block.get("content"), f"{block_location}.content")


def _strip_anthropic_cache_controls(body: dict[str, Any]) -> None:
    if "cache_control" in body:
        _validate_anthropic_cache_control(body["cache_control"], "request")
        body.pop("cache_control")

    _strip_anthropic_content_cache_controls(body.get("system"), "system")
    messages = body.get("messages")
    if isinstance(messages, list):
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            location = f"messages[{index}]"
            if "cache_control" in message:
                _validate_anthropic_cache_control(message["cache_control"], location)
                message.pop("cache_control")
            _strip_anthropic_content_cache_controls(message.get("content"), f"{location}.content")

    tools = body.get("tools")
    if isinstance(tools, list):
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict) or "cache_control" not in tool:
                continue
            location = f"tools[{index}]"
            _validate_anthropic_cache_control(tool["cache_control"], location)
            tool.pop("cache_control")


def _anthropic_prompt_cache_key(body: dict[str, Any], claude_session_id: str | None) -> str | None:
    explicit = body.get("prompt_cache_key")
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ChatGPTOAuthInvalidRequestError("prompt_cache_key must be a non-empty string")
        return explicit
    if claude_session_id is None:
        return None
    if not claude_session_id.strip():
        raise ChatGPTOAuthInvalidRequestError(f"{CLAUDE_CODE_SESSION_HEADER} must be a non-empty string")
    value = f"{_CLAUDE_CACHE_KEY_NAMESPACE}{claude_session_id}".encode()
    return hashlib.sha256(value).hexdigest()


def _merge_anthropic_text(
    converted: dict[str, Any] | None,
    direct: object,
) -> dict[str, Any] | None:
    if direct is None:
        return converted
    if not isinstance(direct, dict):
        raise ChatGPTOAuthInvalidRequestError("text must be an object")
    merged = dict(converted or {})
    for key, value in direct.items():
        if key in merged and merged[key] != value:
            raise ChatGPTOAuthInvalidRequestError(f"text.{key} conflicts with Anthropic output format")
        merged[key] = value
    return merged


def _error_type(exc: BaseException) -> str:
    if isinstance(exc, ChatGPTOAuthError):
        return "chatgpt_oauth_error"
    return "server_error"


# FastAPI is an optional dependency; fail gracefully if missing.
try:
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel
    from starlette.concurrency import run_in_threadpool

    app = FastAPI(
        title="codex-as-api",
        description="Local OpenAI-compatible API server backed by ChatGPT/Codex OAuth.",
        version="0.6.5",
    )

    @app.on_event("startup")
    async def _startup_background_refresh() -> None:
        interval = _env_int(REFRESH_ALL_INTERVAL_ENV, DEFAULT_REFRESH_ALL_INTERVAL)
        _start_background_refresh(interval)
        _start_background_health_pings(_health_check_interval())

    @app.on_event("shutdown")
    async def _shutdown_background_refresh() -> None:
        _stop_background_refresh()
        _stop_background_health_pings()

    # Inbound shared-secret auth (optional for API; required for metrics):
    # CODEX_AS_API_API_KEY — shared secret for API routes and /status; empty/unset disables API auth
    # CODEX_AS_API_METRICS_TOKEN — shared secret for /metrics and /metrics.json; empty/unset rejects
    # CODEX_AS_API_API_KEY_HEADER — custom header name (default X-Api-Key)
    _INBOUND_API_KEY_ENV = "CODEX_AS_API_API_KEY"
    _INBOUND_METRICS_TOKEN_ENV = "CODEX_AS_API_METRICS_TOKEN"
    _INBOUND_API_KEY_HEADER_ENV = "CODEX_AS_API_API_KEY_HEADER"
    _DEFAULT_INBOUND_API_KEY_HEADER = "X-Api-Key"
    _WWW_AUTHENTICATE_BEARER = "Bearer"
    _WWW_AUTHENTICATE_BASIC = 'Basic realm="codex-as-api"'
    _METRICS_PATHS = {"/metrics", "/metrics.json"}

    def _configured_secret(env_name: str) -> str | None:
        configured = os.getenv(env_name)
        if configured is None or not configured.strip():
            return None
        return configured.strip()

    def _basic_auth_password_matches(credentials_b64: str, secret_bytes: bytes) -> bool:
        try:
            decoded = base64.b64decode(credentials_b64, validate=True)
        except (binascii.Error, ValueError):
            return False
        try:
            user_pass = decoded.decode("utf-8")
        except UnicodeDecodeError:
            return False
        _username, separator, password = user_pass.partition(":")
        if not separator:
            return False
        return hmac.compare_digest(password.encode("utf-8"), secret_bytes)

    def _request_matches_secret(request: Request, secret: str) -> bool:
        secret_bytes = secret.encode("utf-8")
        api_key_header = _env_str(_INBOUND_API_KEY_HEADER_ENV, _DEFAULT_INBOUND_API_KEY_HEADER)

        authorization = request.headers.get("authorization")
        if authorization is not None:
            scheme, _, credentials = authorization.partition(" ")
            scheme_lower = scheme.lower()
            if scheme_lower == "bearer" and credentials and hmac.compare_digest(
                credentials.encode("utf-8"), secret_bytes
            ):
                return True
            if scheme_lower == "basic" and credentials and _basic_auth_password_matches(
                credentials.strip(), secret_bytes
            ):
                return True

        header_value = request.headers.get(api_key_header)
        return header_value is not None and hmac.compare_digest(
            header_value.encode("utf-8"),
            secret_bytes,
        )

    def _unauthorized_response() -> JSONResponse:
        response = JSONResponse(
            status_code=401,
            content={"error": {"message": "Unauthorized", "type": "authentication_error"}},
        )
        response.headers.append("WWW-Authenticate", _WWW_AUTHENTICATE_BEARER)
        response.headers.append("WWW-Authenticate", _WWW_AUTHENTICATE_BASIC)
        return response

    @app.middleware("http")
    async def _inbound_api_key_auth(request: Request, call_next):
        if request.url.path == "/health":
            return await call_next(request)

        if request.url.path in _METRICS_PATHS:
            metrics_secret = _configured_secret(_INBOUND_METRICS_TOKEN_ENV)
            if metrics_secret is None or not _request_matches_secret(request, metrics_secret):
                return _unauthorized_response()
            return await call_next(request)

        configured_secret = _configured_secret(_INBOUND_API_KEY_ENV)
        if configured_secret is None:
            return await call_next(request)
        if _request_matches_secret(request, configured_secret):
            return await call_next(request)
        return _unauthorized_response()

    def _coarse_route(path: str) -> str:
        if path == "/health":
            return "health"
        if path == "/metrics" or path == "/metrics.json":
            return "metrics"
        if path == "/v1/chat/completions":
            return "chat"
        if path in {"/v1/compact", "/v1/messages/compact"}:
            return "compact"
        if path.startswith("/v1/messages") or path in {
            "/v1/images/generations",
            "/v1/inspect",
        }:
            return "responses"
        return "other"

    @app.middleware("http")
    async def _request_metrics(request: Request, call_next):
        response = await call_next(request)
        if request.url.path not in {"/metrics", "/metrics.json"} or response.status_code != 200:
            METRICS.record_request(_coarse_route(request.url.path), response.status_code)
        return response

    @app.exception_handler(ChatGPTOAuthError)
    async def _chatgpt_oauth_error_handler(_request: Request, exc: ChatGPTOAuthError) -> JSONResponse:
        status = _error_status(exc)
        return JSONResponse(status_code=status, content={"error": {"message": str(exc), "type": "chatgpt_oauth_error"}})

    # ------------------------------------------------------------------
    # Request/response schemas
    # ------------------------------------------------------------------

    class ChatMessage(BaseModel):
        role: str
        content: str | list[dict[str, Any]] | None = None
        name: str | None = None
        tool_calls: list[dict[str, Any]] | None = None
        tool_call_id: str | None = None

    class ChatCompletionRequest(BaseModel):
        model: str
        messages: list[ChatMessage]
        stream: bool = False
        temperature: float | None = None
        max_tokens: int | None = None
        max_completion_tokens: int | None = None
        stop: str | list[str] | None = None
        tools: list[dict[str, Any]] | None = None
        tool_choice: str | dict[str, Any] | None = None
        reasoning_effort: str | None = None
        reasoning: dict[str, Any] | None = None
        prompt_cache_key: str | None = None
        prompt_cache_options: dict[str, Any] | None = None
        top_p: float | None = None
        frequency_penalty: float | None = None
        presence_penalty: float | None = None
        user: str | None = None
        subagent: str | None = None
        memgen_request: bool | None = None
        previous_response_id: str | None = None
        service_tier: str | None = None
        text: dict[str, Any] | None = None
        verbosity: str | None = None
        safety_identifier: str | None = None
        client_metadata: dict[str, str] | None = None
        codex_metadata: bool | None = None
        responses_lite: bool | str | None = None
        parallel_tool_calls: bool | None = None
        multi_agent: dict[str, Any] | None = None
        programmatic_tool_calling: Any | None = None

    class ImageGenerationRequest(BaseModel):
        model: str
        prompt: str
        size: str | None = "auto"
        reasoning_effort: str | None = None
        reasoning: dict[str, Any] | None = None
        responses_lite: bool | str | None = None
        prompt_cache_options: dict[str, Any] | None = None
        verbosity: str | None = None
        safety_identifier: str | None = None
        multi_agent: dict[str, Any] | None = None
        programmatic_tool_calling: Any | None = None
        tools: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _openai_model_id(request_model: str | None = None) -> str:
        return f"codex-oauth:{request_model or MODEL}"

    def _request_messages_to_internal(messages: list[ChatMessage], *, model: str) -> list[Message]:
        result: list[Message] = []
        for msg in messages:
            role = _map_role(msg.role)
            content, content_parts = _normalize_content(role, msg.content, model=model)
            tool_calls = _parse_tool_calls(msg.tool_calls) if msg.tool_calls else ()
            tool_call_id = msg.tool_call_id
            name = msg.name
            if role is MessageRole.TOOL:
                tool_call_id = msg.tool_call_id or msg.name or "tool-call"
                name = msg.name or msg.tool_call_id or "tool"
            result.append(
                Message(
                    role=role,
                    content=content,
                    tool_calls=tool_calls,
                    tool_call_id=tool_call_id,
                    name=name,
                    content_parts=content_parts,
                )
            )
        return result

    def _map_role(role: str) -> MessageRole:
        mapping = {
            "system": MessageRole.SYSTEM,
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
            "tool": MessageRole.TOOL,
        }
        return mapping.get(role.lower(), MessageRole.USER)

    def _normalize_content(
        role: MessageRole,
        content: str | list[dict[str, Any]] | None,
        *,
        model: str,
    ) -> tuple[str, tuple[dict[str, object], ...]]:
        if content is None:
            return "", ()
        if isinstance(content, str):
            return content, ()
        if isinstance(content, list):
            text_parts: list[str] = []
            wire_parts: list[dict[str, object]] = []
            for index, item in enumerate(content):
                if not isinstance(item, dict):
                    raise ChatGPTOAuthInvalidRequestError(f"message content item {index} must be an object")
                item_type = item.get("type")
                if item.get("prompt_cache_breakpoint") is not None:
                    raise ChatGPTOAuthInvalidRequestError(
                        "prompt_cache_breakpoint is not supported by the ChatGPT Codex OAuth transport"
                    )
                if item_type in {"text", "input_text", "output_text"}:
                    text = item.get("text")
                    if not isinstance(text, str):
                        raise ChatGPTOAuthInvalidRequestError(
                            f"message text content item {index} requires a string text field"
                        )
                    text_parts.append(text)
                    wire: dict[str, object] = {
                        "type": "output_text" if role is MessageRole.ASSISTANT else "input_text",
                        "text": text,
                    }
                    wire_parts.append(wire)
                    continue
                if item_type in {"image_url", "input_image"}:
                    if role is not MessageRole.USER:
                        raise ChatGPTOAuthInvalidRequestError("image content is only supported on user messages")
                    raw_image = item.get("image_url")
                    if isinstance(raw_image, dict):
                        image_url = raw_image.get("url")
                        detail = raw_image.get("detail", item.get("detail"))
                    else:
                        image_url = raw_image
                        detail = item.get("detail")
                    if not isinstance(image_url, str) or image_url == "":
                        raise ChatGPTOAuthInvalidRequestError(
                            f"message image content item {index} requires a non-empty image URL"
                        )
                    if detail is not None and (
                        not isinstance(detail, str) or detail not in {"auto", "low", "high", "original"}
                    ):
                        raise ChatGPTOAuthInvalidRequestError("image detail must be one of: auto, low, high, original")
                    image_wire: dict[str, object] = {
                        "type": "input_image",
                        "image_url": image_url,
                    }
                    if detail is not None:
                        image_wire["detail"] = cast(str, detail)
                    wire_parts.append(image_wire)
                    continue
                raise ChatGPTOAuthInvalidRequestError(
                    f"message content type {item_type!r} is not supported by the Codex Responses adapter"
                )
            return "".join(text_parts), tuple(wire_parts)
        raise ChatGPTOAuthInvalidRequestError("message content must be a string, array, or null")

    def _parse_tool_calls(raw: list[dict[str, Any]] | None) -> tuple[Any, ...]:
        from .messages import ToolCall

        if not raw:
            return ()
        calls = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            call_id = item.get("id") or item.get("call_id") or str(uuid.uuid4().hex)
            func = item.get("function") or {}
            name = func.get("name") if isinstance(func, dict) else item.get("name")
            args = func.get("arguments") if isinstance(func, dict) else item.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    parsed = {"input": args}
            elif isinstance(args, dict):
                parsed = args
            else:
                parsed = {}
            if name:
                calls.append(ToolCall(id=str(call_id), name=str(name), arguments=parsed))
        return tuple(calls)

    def _parse_tools(raw: list[dict[str, Any]] | None) -> list[ToolSchema] | None:
        if not raw:
            return None
        schemas = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ChatGPTOAuthInvalidRequestError(f"tools item {index} must be an object")
            if item.get("type") == "programmatic_tool_calling":
                raise ChatGPTOAuthInvalidRequestError(
                    "programmatic_tool_calling requires native Responses program/caller replay "
                    "and is not supported by this Chat facade"
                )
            func = item.get("function") or item
            if not isinstance(func, dict):
                raise ChatGPTOAuthInvalidRequestError(f"tools item {index} function must be an object")
            if any(key in func or key in item for key in ("allowed_callers", "output_schema")):
                raise ChatGPTOAuthInvalidRequestError(
                    "allowed_callers and output_schema require native Programmatic Tool Calling lifecycle support"
                )
            name = func.get("name")
            desc = func.get("description") or ""
            params = func.get("parameters") or {}
            if name:
                schemas.append(
                    ToolSchema(
                        name=str(name), description=str(desc), parameters=params if isinstance(params, dict) else {}
                    )
                )
        return schemas if schemas else None

    def _reject_unsupported_generation_features(body: dict[str, Any]) -> None:
        if body.get("multi_agent") is not None:
            raise ChatGPTOAuthInvalidRequestError(
                "multi_agent requires native Responses beta agent-item lifecycle support"
            )
        if body.get("programmatic_tool_calling") is not None:
            raise ChatGPTOAuthInvalidRequestError(
                "programmatic_tool_calling requires native Responses program/caller replay support"
            )
        raw_tools = body.get("tools")
        if raw_tools is None:
            return
        if not isinstance(raw_tools, list):
            raise ChatGPTOAuthInvalidRequestError("tools must be an array when provided")
        for index, item in enumerate(raw_tools):
            if not isinstance(item, dict):
                raise ChatGPTOAuthInvalidRequestError(f"tools item {index} must be an object")
            if item.get("type") == "programmatic_tool_calling":
                raise ChatGPTOAuthInvalidRequestError(
                    "programmatic_tool_calling requires native Responses program/caller replay support"
                )
            func = item.get("function")
            function_fields = func if isinstance(func, dict) else {}
            if "allowed_callers" in item or "allowed_callers" in function_fields:
                raise ChatGPTOAuthInvalidRequestError(
                    "allowed_callers requires native Programmatic Tool Calling lifecycle support"
                )
            if "output_schema" in item or "output_schema" in function_fields:
                raise ChatGPTOAuthInvalidRequestError(
                    "output_schema requires native Programmatic Tool Calling lifecycle support"
                )

    def _reasoning_fields(
        legacy_effort: str | None,
        reasoning: object,
    ) -> tuple[str | None, str | None, str | None]:
        if reasoning is None:
            return _request_reasoning_effort(legacy_effort), None, None
        if not isinstance(reasoning, dict):
            raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
        unknown = sorted(set(reasoning) - {"effort", "mode", "context"})
        if unknown:
            raise ChatGPTOAuthInvalidRequestError("reasoning contains unsupported fields: " + ", ".join(unknown))
        nested_effort = reasoning.get("effort")
        if nested_effort is not None and (not isinstance(nested_effort, str) or nested_effort == ""):
            raise ChatGPTOAuthInvalidRequestError("reasoning.effort must be a non-empty string when provided")
        if legacy_effort is not None and nested_effort is not None and legacy_effort != nested_effort:
            raise ChatGPTOAuthInvalidRequestError("reasoning_effort conflicts with reasoning.effort")
        mode = reasoning.get("mode")
        if mode is not None and (not isinstance(mode, str) or mode not in {"standard", "pro"}):
            raise ChatGPTOAuthInvalidRequestError("reasoning.mode must be one of: standard, pro")
        context = reasoning.get("context")
        if context is not None and (
            not isinstance(context, str) or context not in {"auto", "current_turn", "all_turns"}
        ):
            raise ChatGPTOAuthInvalidRequestError("reasoning.context must be one of: auto, current_turn, all_turns")
        requested_effort = cast(str | None, nested_effort or legacy_effort)
        return (
            _request_reasoning_effort(requested_effort),
            cast(str | None, mode),
            cast(str | None, context),
        )

    def _normalize_stop(stop: str | list[str] | None) -> list[str] | None:
        if stop is None:
            return None
        if isinstance(stop, str):
            return [stop]
        return list(stop)

    def _max_tokens_from_request(req: ChatCompletionRequest) -> int | None:
        if req.max_completion_tokens is not None:
            return req.max_completion_tokens
        return req.max_tokens

    def _context_window(model: str | None = None) -> int:
        selected_model = MODEL if model is None else model
        capability = capability_for_model(selected_model)
        if CODEX_CONFIG.model_context_window is not None:
            if capability.max_context_window is not None:
                return min(CODEX_CONFIG.model_context_window, capability.max_context_window)
            return CODEX_CONFIG.model_context_window
        return capability.context_window or DEFAULT_CONTEXT_WINDOW

    def _auto_compact_token_limit(model: str | None = None) -> int:
        selected_model = MODEL if model is None else model
        has_resolved_context = (
            CODEX_CONFIG.model_context_window is not None
            or capability_for_model(selected_model).context_window is not None
        )
        if CODEX_CONFIG.model_auto_compact_token_limit is not None:
            return min(CODEX_CONFIG.model_auto_compact_token_limit, _context_window(selected_model) * 9 // 10)
        if has_resolved_context:
            return _context_window(selected_model) * 9 // 10
        return _context_window(selected_model) * 4 // 5

    def _request_reasoning_effort(requested: str | None) -> str | None:
        if requested is not None:
            if not isinstance(requested, str) or requested == "":
                raise ChatGPTOAuthInvalidRequestError("reasoning_effort must be a non-empty string when provided")
            return requested
        effort = CODEX_CONFIG.model_reasoning_effort
        if effort is not None and (not isinstance(effort, str) or effort == ""):
            raise ChatGPTOAuthError("reasoning_effort must be a non-empty string when provided")
        return effort

    def _configured_reasoning_effort() -> str | None:
        configured = CODEX_CONFIG.model_reasoning_effort
        effort = configured if configured is not None else capability_for_model(MODEL).default_reasoning_effort
        if effort is not None and (not isinstance(effort, str) or effort == ""):
            raise ChatGPTOAuthError("reasoning_effort must be a non-empty string when provided")
        return effort

    def _messages_from_compact_body(
        body: dict[str, Any],
        *,
        anthropic: bool = False,
    ) -> tuple[list[Message], list[ToolSchema] | None, str | None, dict[str, Any] | None]:
        messages_value = body.get("messages")
        if anthropic or any(key in body for key in ("system", "thinking", "tool_choice", "stop_sequences")):
            _strip_anthropic_cache_controls(body)
            _validate_anthropic_context_management(body.get("context_management"))
            anthropic_messages = cast(list[dict[str, Any]], messages_value) if isinstance(messages_value, list) else []
            max_tokens_value = body.get("max_tokens")
            try:
                messages, tools, _tool_choice, _stop, reasoning_effort, text = anthropic_request_to_internal(
                    model=str(body.get("model") or MODEL),
                    messages=anthropic_messages,
                    system=body.get("system"),
                    max_tokens=max_tokens_value if isinstance(max_tokens_value, int) else 4096,
                    tools=body.get("tools") if isinstance(body.get("tools"), list) else None,
                    tool_choice=body.get("tool_choice") if isinstance(body.get("tool_choice"), dict) else None,
                    stop_sequences=body.get("stop_sequences") if isinstance(body.get("stop_sequences"), list) else None,
                    thinking=body.get("thinking") if isinstance(body.get("thinking"), dict) else None,
                    output_format=_anthropic_output_format_from_body(body),
                    output_config=body.get("output_config"),
                )
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
            return messages, tools, reasoning_effort, text

        raw_messages: list[Any] = messages_value if isinstance(messages_value, list) else []
        messages = _request_messages_to_internal(
            [ChatMessage.model_validate(m) for m in raw_messages],
            model=MODEL,
        )
        raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        return messages, _parse_tools(raw_tools), None, None

    def _json_token_count(value: Any) -> int:
        serialized = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
        return count_ordinary(serialized)

    def _estimate_input_tokens(messages: list[Message], tools: list[ToolSchema] | None = None) -> int:
        """Count the model-visible request with bundled o200k_base encode_ordinary."""
        total = 8
        image_tokens = 0
        for message in messages:
            total += 3 + count_ordinary(message.role.value) + count_ordinary(message.content)
            image_tokens += len(message.images) * 8500
            if message.tool_calls:
                total += _json_token_count(
                    [
                        {
                            "id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": tool_call.arguments,
                        }
                        for tool_call in message.tool_calls
                    ]
                )
            if message.tool_call_id:
                total += count_ordinary(message.tool_call_id)
            if message.name:
                total += count_ordinary(message.name)
            if message.reasoning_content:
                total += count_ordinary(message.reasoning_content)
        if tools:
            total += _json_token_count(
                [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                    for tool in tools
                ]
            )
        return total + image_tokens

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    def _pool_status_data() -> dict[str, Any]:
        pool = _get_auth_pool()
        return {
            "auth_available": pool.any_available(),
            "auth_accounts": pool.snapshot(),
            "model": MODEL,
            "context_window": _context_window(),
            "auto_compact_token_limit": _auto_compact_token_limit(),
            "reasoning_effort": _configured_reasoning_effort(),
        }

    def _render_status_html(data: dict[str, Any]) -> str:
        overall = "ok" if data["auth_available"] else "degraded"
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        model = html.escape(str(data["model"]))
        reasoning = data["reasoning_effort"]
        reasoning_display = html.escape(str(reasoning)) if reasoning is not None else "—"
        context_window = html.escape(f"{data['context_window']:,}")
        auth_available = "yes" if data["auth_available"] else "no"
        status_class = "ok" if overall == "ok" else "degraded"

        account_rows: list[str] = []
        for index, account in enumerate(data["auth_accounts"]):
            if not isinstance(account, dict):
                continue
            name = html.escape(str(account.get("id") or f"account-{index + 1}"))
            available = account.get("available")
            cooling = account.get("cooling_down")
            if available and not cooling:
                state = "available"
                state_class = "ok"
            elif cooling:
                state = "cooling_down"
                state_class = "warn"
            else:
                state = "unavailable"
                state_class = "bad"
            account_rows.append(
                f'<tr><td>{name}</td><td class="{state_class}">{html.escape(state)}</td></tr>'
            )
        accounts_table = (
            "<table><thead><tr><th>Account</th><th>State</th></tr></thead>"
            f"<tbody>{''.join(account_rows)}</tbody></table>"
            if account_rows
            else "<p>No auth accounts configured.</p>"
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>codex-as-api status</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #0f1419;
    --card: #1a2332;
    --text: #e7ecf3;
    --muted: #9aa8bc;
    --ok: #3dd68c;
    --warn: #f5c451;
    --bad: #ff6b6b;
    --accent: #6cb6ff;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #1b2430;
      --muted: #5c6b7a;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 1.25rem;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 1.125rem;
    line-height: 1.5;
    background: var(--bg);
    color: var(--text);
  }}
  h1 {{
    margin: 0 0 0.5rem;
    font-size: 1.75rem;
    font-weight: 700;
  }}
  .subtitle {{
    margin: 0 0 1.25rem;
    color: var(--muted);
    font-size: 1rem;
  }}
  .card {{
    background: var(--card);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.12);
  }}
  .status-badge {{
    display: inline-block;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.25rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .status-badge.ok {{ background: rgba(61, 214, 140, 0.18); color: var(--ok); }}
  .status-badge.degraded {{ background: rgba(245, 196, 81, 0.18); color: var(--warn); }}
  dl {{
    margin: 0;
    display: grid;
    grid-template-columns: minmax(8rem, 40%) 1fr;
    gap: 0.65rem 1rem;
  }}
  dt {{
    margin: 0;
    color: var(--muted);
    font-weight: 600;
  }}
  dd {{ margin: 0; font-weight: 500; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 1.05rem;
  }}
  th, td {{
    padding: 0.65rem 0.25rem;
    text-align: left;
    border-bottom: 1px solid rgba(127, 127, 127, 0.25);
  }}
  th {{ color: var(--muted); font-size: 0.95rem; }}
  td.ok {{ color: var(--ok); font-weight: 700; }}
  td.warn {{ color: var(--warn); font-weight: 700; }}
  td.bad {{ color: var(--bad); font-weight: 700; }}
  footer {{
    margin-top: 1.25rem;
    color: var(--muted);
    font-size: 0.95rem;
  }}
</style>
</head>
<body>
  <h1>codex-as-api</h1>
  <p class="subtitle">Proxy health dashboard</p>
  <div class="card">
    <p><span class="status-badge {status_class}">{html.escape(overall)}</span></p>
  </div>
  <div class="card">
    <dl>
      <dt>Model</dt><dd>{model}</dd>
      <dt>Reasoning effort</dt><dd>{reasoning_display}</dd>
      <dt>Context window</dt><dd>{context_window}</dd>
      <dt>Auth available</dt><dd>{html.escape(auth_available)}</dd>
    </dl>
  </div>
  <div class="card">
    <h2 style="margin:0 0 0.75rem;font-size:1.25rem;">Auth accounts</h2>
    {accounts_table}
  </div>
  <footer>Generated {html.escape(generated_at)}</footer>
</body>
</html>"""

    def _metrics_kwargs() -> dict[str, Any]:
        pool = _get_auth_pool()
        return {
            "model": MODEL,
            "reasoning_effort": _configured_reasoning_effort(),
            "context_window": _context_window(),
            "auto_compact_token_limit": _auto_compact_token_limit(),
            "accounts": pool.snapshot(),
            "pin_count": pool.pin_count(),
            "pin_ttl_seconds": pool.pin_ttl_seconds(),
            "inbound_auth_enabled": _inbound_auth_enabled(),
            "rate_limit_cooldown_seconds": pool.rate_limit_cooldown_seconds(),
            "failure_cooldown_seconds": pool.failure_cooldown_seconds(),
            "refresh_interval_seconds": _env_int(REFRESH_ALL_INTERVAL_ENV, DEFAULT_REFRESH_ALL_INTERVAL),
            "health_cache_ttl_seconds": _health_check_interval(),
            "health_probe_timeout_seconds": _env_int(HEALTH_PROBE_TIMEOUT_ENV, DEFAULT_HEALTH_PROBE_TIMEOUT),
            "health_ping_ttl_seconds": _health_ping_ttl(),
            "health_pings": _health_ping_snapshot(),
        }

    def _wants_metrics_json(request: Request) -> bool:
        if request.url.path == "/metrics.json":
            return True
        accept = request.headers.get("accept", "")
        return "application/json" in accept.lower() and "text/plain" not in accept.lower()

    @app.get("/health")
    async def health() -> Response:
        healthy = _cached_health_check()
        return Response(content=b"", status_code=200 if healthy else 503)

    @app.get("/metrics", response_class=Response)
    @app.get("/metrics.json", response_class=Response)
    async def metrics(request: Request) -> Response:
        METRICS.record_request("metrics", 200)
        kwargs = _metrics_kwargs()
        if _wants_metrics_json(request):
            return JSONResponse(content=METRICS.render_json(**kwargs))
        return Response(
            content=METRICS.render(**kwargs),
            media_type="text/plain; version=0.0.4",
        )

    @app.get("/status", response_class=HTMLResponse)
    async def status_page() -> HTMLResponse:
        data = _pool_status_data()
        return HTMLResponse(content=_render_status_html(data), media_type="text/html; charset=utf-8")

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest, http_request: Request
    ) -> JSONResponse | StreamingResponse:
        provider = _get_provider()
        _reject_unsupported_generation_features(
            {
                "multi_agent": request.multi_agent,
                "programmatic_tool_calling": request.programmatic_tool_calling,
                "tools": request.tools,
            }
        )
        messages = _request_messages_to_internal(request.messages, model=request.model)
        tools = _parse_tools(request.tools)
        stop = _normalize_stop(request.stop)
        max_tokens = _max_tokens_from_request(request)

        subagent = request.subagent or http_request.headers.get("x-openai-subagent")
        memgen_request_header = http_request.headers.get("x-openai-memgen-request")
        memgen_request: bool | None = request.memgen_request
        if memgen_request is None and memgen_request_header is not None:
            memgen_request = memgen_request_header.lower() not in ("false", "0", "")
        previous_response_id = request.previous_response_id
        reasoning_effort, reasoning_mode, reasoning_context = _reasoning_fields(
            request.reasoning_effort,
            request.reasoning,
        )

        if request.stream:
            prepared_request = provider.preflight_chat(
                messages,
                model=request.model,
                tools=tools,
                tool_choice=request.tool_choice,
                temperature=request.temperature,
                reasoning_effort=reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                max_tokens=max_tokens,
                stop=stop,
                prompt_cache_key=request.prompt_cache_key,
                previous_response_id=previous_response_id,
                service_tier=request.service_tier,
                text=request.text,
                client_metadata=request.client_metadata,
                codex_metadata=request.codex_metadata,
                responses_lite=request.responses_lite,
                parallel_tool_calls=request.parallel_tool_calls,
                safety_identifier=request.safety_identifier,
                prompt_cache_options=request.prompt_cache_options,
                verbosity=request.verbosity,
            )

            def _stream() -> Iterator[str]:
                request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                created = int(time.time())
                model = _openai_model_id(request.model)

                # SSE preamble
                preamble = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(preamble)}\n\n"

                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                tool_calls_buffer: list[dict[str, Any]] = []
                usage_dict: dict[str, Any] | None = None

                def _provider_events() -> Iterator[dict[str, Any]]:
                    try:
                        yield from provider.chat_stream(
                            messages,
                            model=request.model,
                            tools=tools,
                            tool_choice=request.tool_choice,
                            temperature=request.temperature,
                            reasoning_effort=reasoning_effort,
                            reasoning_mode=reasoning_mode,
                            reasoning_context=reasoning_context,
                            max_tokens=max_tokens,
                            stop=stop,
                            prompt_cache_key=request.prompt_cache_key,
                            subagent=subagent,
                            memgen_request=memgen_request,
                            previous_response_id=previous_response_id,
                            service_tier=request.service_tier,
                            text=request.text,
                            client_metadata=request.client_metadata,
                            codex_metadata=request.codex_metadata,
                            responses_lite=request.responses_lite,
                            parallel_tool_calls=request.parallel_tool_calls,
                            safety_identifier=request.safety_identifier,
                            prompt_cache_options=request.prompt_cache_options,
                            verbosity=request.verbosity,
                            _prepared_request=prepared_request,
                        )
                    except Exception as exc:  # noqa: BLE001 - serialize runtime stream failures in-band
                        yield {"type": "_stream_error", "error": exc}

                for event in _provider_events():
                    typ = event.get("type")
                    if typ == "_stream_error":
                        exc = event["error"]
                        yield f"data: {json.dumps({'error': {'message': str(exc), 'type': _error_type(exc)}})}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    if typ == "content":
                        text = str(event.get("text", ""))
                        content_parts.append(text)
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif typ == "reasoning_delta":
                        text = str(event.get("text", ""))
                        reasoning_parts.append(text)
                        # OpenAI-compatible reasoning field
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif typ == "reasoning_raw_delta":
                        text = str(event.get("text", ""))
                        reasoning_parts.append(text)
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning": text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif typ == "tool_call":
                        tool_index = len(tool_calls_buffer)
                        tc = {
                            "index": tool_index,
                            "id": event.get("id"),
                            "type": "function",
                            "function": {
                                "name": event.get("name"),
                                "arguments": json.dumps(event.get("arguments") or {}),
                            },
                        }
                        tool_calls_buffer.append(tc)
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif typ == "finish":
                        usage = event.get("usage")
                        if isinstance(usage, dict):
                            usage_dict = usage
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": event.get("finish_reason") or "stop",
                                }
                            ],
                        }
                        if isinstance(event.get("response_id"), str):
                            chunk["response_id"] = event["response_id"]
                        yield f"data: {json.dumps(chunk)}\n\n"

                # Usage summary chunk if available
                if usage_dict:
                    u = usage_dict
                    prompt_tokens = u.get("prompt_tokens", u.get("input_tokens", 0))
                    completion_tokens = u.get("completion_tokens", u.get("output_tokens", 0))
                    finish_usage: dict[str, Any] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": u.get(
                            "total_tokens",
                            prompt_tokens + completion_tokens,
                        ),
                    }
                    finish_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": finish_usage,
                    }
                    token_details = u.get("input_tokens_details", u.get("prompt_tokens_details"))
                    finish_usage["prompt_tokens_details"] = {
                        key: token_details.get(key, 0) if isinstance(token_details, dict) else 0
                        for key in ("cached_tokens", "cache_write_tokens")
                    }
                    yield f"data: {json.dumps(finish_chunk)}\n\n"

                yield "data: [DONE]\n\n"

            return StreamingResponse(_stream(), media_type="text/event-stream")

        # Non-streaming
        response = provider.chat(
            messages,
            model=request.model,
            tools=tools,
            tool_choice=request.tool_choice,
            temperature=request.temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            max_tokens=max_tokens,
            stop=stop,
            prompt_cache_key=request.prompt_cache_key,
            subagent=subagent,
            memgen_request=memgen_request,
            previous_response_id=previous_response_id,
            service_tier=request.service_tier,
            text=request.text,
            client_metadata=request.client_metadata,
            codex_metadata=request.codex_metadata,
            responses_lite=request.responses_lite,
            parallel_tool_calls=request.parallel_tool_calls,
            safety_identifier=request.safety_identifier,
            prompt_cache_options=request.prompt_cache_options,
            verbosity=request.verbosity,
        )

        choices: list[dict[str, Any]] = [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response.content,
                },
                "finish_reason": response.finish_reason,
            }
        ]

        if response.tool_calls:
            choices[0]["message"]["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in response.tool_calls
            ]

        if response.reasoning_content:
            choices[0]["message"]["reasoning_content"] = response.reasoning_content

        result: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": _openai_model_id(request.model),
            "choices": choices,
        }
        if response.response_id is not None:
            result["response_id"] = response.response_id

        if response.usage:
            result["usage"] = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
                or (response.usage.prompt_tokens + response.usage.completion_tokens),
            }
            result["usage"]["prompt_tokens_details"] = {
                "cached_tokens": response.usage.cached_tokens,
                "cache_write_tokens": response.usage.cache_write_tokens,
            }

        return JSONResponse(content=result)

    @app.post("/v1/images/generations")
    async def images_generations(request: ImageGenerationRequest) -> JSONResponse:
        provider = _get_provider()
        _reject_unsupported_generation_features(
            {
                "multi_agent": request.multi_agent,
                "programmatic_tool_calling": request.programmatic_tool_calling,
                "tools": request.tools,
            }
        )
        reasoning_effort, reasoning_mode, reasoning_context = _reasoning_fields(
            request.reasoning_effort,
            request.reasoning,
        )
        images = provider.generate_image(
            request.prompt,
            model=request.model,
            size=request.size,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=request.responses_lite,
            safety_identifier=request.safety_identifier,
            prompt_cache_options=request.prompt_cache_options,
            verbosity=request.verbosity,
        )
        data = [
            {
                "url": image.get("result"),
                "revised_prompt": image.get("revised_prompt") or request.prompt,
            }
            for image in images
            if image.get("result")
        ]
        return JSONResponse(content={"created": int(time.time()), "data": data})

    # ------------------------------------------------------------------
    # Anthropic Messages API compatible endpoint
    # ------------------------------------------------------------------

    from .anthropic_adapter import (
        anthropic_request_to_internal,
        anthropic_stream_adapter,
        format_anthropic_error,
        internal_response_to_anthropic,
    )

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(http_request: Request) -> JSONResponse:
        body = await http_request.json()
        for field in ("multi_agent", "programmatic_tool_calling"):
            if body.get(field) is not None:
                return JSONResponse(
                    status_code=400,
                    content=format_anthropic_error(
                        400,
                        f"{field} is not supported by this Anthropic facade",
                    ),
                )
        try:
            _strip_anthropic_cache_controls(body)
            _validate_anthropic_context_management(body.get("context_management"))
            messages, tools, _tool_choice, _stop, _reasoning_effort, _text = anthropic_request_to_internal(
                model=body.get("model"),
                messages=body.get("messages") or [],
                system=body.get("system"),
                max_tokens=body.get("max_tokens", 4096),
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
                stop_sequences=body.get("stop_sequences"),
                thinking=body.get("thinking"),
                output_format=_anthropic_output_format_from_body(body),
                output_config=body.get("output_config"),
            )
            input_tokens = _estimate_input_tokens(messages, tools)
            request_model = _anthropic_backend_model(body.get("model"))
        except Exception as exc:
            return JSONResponse(status_code=400, content=format_anthropic_error(400, str(exc)))
        return JSONResponse(
            content={
                "input_tokens": input_tokens,
                "context_window": _context_window(request_model),
                "auto_compact_token_limit": _auto_compact_token_limit(request_model),
            }
        )

    @app.post("/v1/messages", response_model=None)
    async def anthropic_messages(http_request: Request) -> JSONResponse | StreamingResponse:
        provider = _get_provider()
        body = await http_request.json()

        if body.get("multi_agent") is not None:
            return JSONResponse(
                status_code=400,
                content=format_anthropic_error(
                    400,
                    "multi_agent requires native Responses beta agent-item lifecycle support "
                    "and is not supported by this Anthropic facade",
                ),
            )
        if body.get("programmatic_tool_calling") is not None:
            return JSONResponse(
                status_code=400,
                content=format_anthropic_error(
                    400,
                    "programmatic_tool_calling requires native Responses program/caller replay support "
                    "and is not supported by this Anthropic facade",
                ),
            )

        try:
            if body.get("previous_response_id") is not None:
                raise ChatGPTOAuthInvalidRequestError(
                    "previous_response_id is not supported by the Anthropic Messages endpoint"
                )
            _strip_anthropic_cache_controls(body)
            prompt_cache_key = _anthropic_prompt_cache_key(
                body,
                http_request.headers.get(CLAUDE_CODE_SESSION_HEADER),
            )
            _validate_anthropic_context_management(body.get("context_management"))
            messages, tools, tool_choice, stop, reasoning_effort, text = anthropic_request_to_internal(
                model=body.get("model", MODEL),
                messages=body.get("messages", []),
                system=body.get("system"),
                max_tokens=body.get("max_tokens", 4096),
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
                stop_sequences=body.get("stop_sequences"),
                thinking=body.get("thinking"),
                output_format=_anthropic_output_format_from_body(body),
                output_config=body.get("output_config"),
            )
        except Exception as exc:
            return JSONResponse(status_code=400, content=format_anthropic_error(400, str(exc)))

        stream = body.get("stream", False)
        responses_lite = body.get("responses_lite")
        client_model = body.get("model") or "claude-sonnet-4-5"
        request_model = _anthropic_backend_model(client_model)
        try:
            explicit_effort = body.get("reasoning_effort")
            if explicit_effort is not None and reasoning_effort is not None and explicit_effort != reasoning_effort:
                raise ChatGPTOAuthInvalidRequestError("reasoning_effort conflicts with Anthropic thinking")
            effective_reasoning_effort, reasoning_mode, reasoning_context = _reasoning_fields(
                cast(str | None, explicit_effort or reasoning_effort),
                body.get("reasoning"),
            )
            service_tier = _anthropic_service_tier(body)
        except ChatGPTOAuthError as exc:
            status = _error_status(exc)
            return JSONResponse(status_code=status, content=format_anthropic_error(status, str(exc)))

        if stream:
            try:
                prepared_request = provider.preflight_chat(
                    messages,
                    model=request_model,
                    tools=tools,
                    tool_choice=tool_choice,
                    reasoning_effort=effective_reasoning_effort,
                    reasoning_mode=reasoning_mode,
                    reasoning_context=reasoning_context,
                    stop=stop,
                    prompt_cache_key=prompt_cache_key,
                    text=text,
                    codex_metadata=False,
                    responses_lite=responses_lite,
                    safety_identifier=body.get("safety_identifier"),
                    prompt_cache_options=body.get("prompt_cache_options"),
                    verbosity=body.get("verbosity"),
                    service_tier=service_tier,
                )
            except ChatGPTOAuthError as exc:
                status = _error_status(exc)
                return JSONResponse(status_code=status, content=format_anthropic_error(status, str(exc)))

            def _stream() -> Iterator[str]:
                request_id = f"msg_{uuid.uuid4().hex[:24]}"
                try:
                    yield from anthropic_stream_adapter(
                        provider.chat_stream(
                            messages,
                            model=request_model,
                            tools=tools,
                            tool_choice=tool_choice,
                            reasoning_effort=effective_reasoning_effort,
                            reasoning_mode=reasoning_mode,
                            reasoning_context=reasoning_context,
                            stop=stop,
                            prompt_cache_key=prompt_cache_key,
                            text=text,
                            codex_metadata=False,
                            responses_lite=responses_lite,
                            safety_identifier=body.get("safety_identifier"),
                            prompt_cache_options=body.get("prompt_cache_options"),
                            verbosity=body.get("verbosity"),
                            service_tier=service_tier,
                            _prepared_request=prepared_request,
                        ),
                        model=client_model,
                        request_id=request_id,
                    )
                except Exception as exc:  # noqa: BLE001 - serialize runtime stream failures in-band
                    status = _error_status(exc) if isinstance(exc, ChatGPTOAuthError) else 500
                    error = format_anthropic_error(status, str(exc))
                    yield f"event: error\ndata: {json.dumps(error, ensure_ascii=False)}\n\n"

            try:
                return StreamingResponse(_stream(), media_type="text/event-stream")
            except ChatGPTOAuthError as exc:
                status = _error_status(exc)
                return JSONResponse(status_code=status, content=format_anthropic_error(status, str(exc)))

        # Non-streaming
        try:
            response = provider.chat(
                messages,
                model=request_model,
                tools=tools,
                tool_choice=tool_choice,
                reasoning_effort=effective_reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                stop=stop,
                prompt_cache_key=prompt_cache_key,
                text=text,
                codex_metadata=False,
                responses_lite=responses_lite,
                safety_identifier=body.get("safety_identifier"),
                prompt_cache_options=body.get("prompt_cache_options"),
                verbosity=body.get("verbosity"),
                service_tier=service_tier,
            )
        except ChatGPTOAuthError as exc:
            status = _error_status(exc)
            return JSONResponse(status_code=status, content=format_anthropic_error(status, str(exc)))

        request_id = f"msg_{uuid.uuid4().hex[:24]}"
        result = internal_response_to_anthropic(response, client_model, request_id)
        return JSONResponse(content=result)

    # ------------------------------------------------------------------
    # Custom endpoints (not in standard OpenAI API, but exposed for full feature routing)
    # ------------------------------------------------------------------

    @app.post("/v1/inspect")
    async def inspect(request: Request) -> JSONResponse:
        """Inspect images with a text prompt.

        Body: {"prompt": str, "images": [{"image_url": "data:image/..."}, ...], "reasoning_effort": str?}
        """
        provider = _get_provider()
        body = await request.json()
        _reject_unsupported_generation_features(body)
        prompt = str(body.get("prompt", ""))
        images = body.get("images") or []
        reasoning_effort, reasoning_mode, reasoning_context = _reasoning_fields(
            body.get("reasoning_effort"),
            body.get("reasoning"),
        )
        result = provider.inspect_images(
            prompt,
            model=MODEL,
            images=images,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=body.get("responses_lite"),
            safety_identifier=body.get("safety_identifier"),
            prompt_cache_options=body.get("prompt_cache_options"),
            verbosity=body.get("verbosity"),
        )
        return JSONResponse(content={"content": result})

    @app.post("/v1/compact")
    @app.post("/v1/messages/compact")
    async def compact(request: Request) -> JSONResponse:
        """Compact a conversation into a checkpoint for continuation.

        Body: {"messages": [{"role": "system|user|assistant|tool", "content": str, ...}], "reasoning_effort": str?}
        Also accepts Anthropic Messages fields at /v1/messages/compact.
        """
        provider = _get_provider()
        body = await request.json()
        _reject_unsupported_generation_features(body)
        for field in ("safety_identifier", "include", "prompt_cache_retention"):
            if body.get(field) is not None:
                raise ChatGPTOAuthInvalidRequestError(f"{field} is not supported by the compact facade")
        messages, tools, reasoning_effort, anthropic_text = _messages_from_compact_body(
            body,
            anthropic=request.url.path == "/v1/messages/compact",
        )
        nested_reasoning = body.get("reasoning")
        nested_effort: object = None
        if nested_reasoning is not None:
            if not isinstance(nested_reasoning, dict):
                raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
            if any(key in nested_reasoning for key in ("mode", "context")):
                raise ChatGPTOAuthInvalidRequestError("compact does not support reasoning.mode or reasoning.context")
            unknown = sorted(set(nested_reasoning) - {"effort"})
            if unknown:
                raise ChatGPTOAuthInvalidRequestError(
                    "compact reasoning contains unsupported fields: " + ", ".join(unknown)
                )
            nested_effort = nested_reasoning.get("effort")
            if nested_effort is not None and (not isinstance(nested_effort, str) or nested_effort == ""):
                raise ChatGPTOAuthInvalidRequestError("reasoning.effort must be a non-empty string when provided")
        effort_candidates = [
            value for value in (body.get("reasoning_effort"), nested_effort, reasoning_effort) if value is not None
        ]
        if any(not isinstance(value, str) or value == "" for value in effort_candidates):
            raise ChatGPTOAuthInvalidRequestError("reasoning effort fields must be non-empty strings")
        if effort_candidates and any(value != effort_candidates[0] for value in effort_candidates[1:]):
            raise ChatGPTOAuthInvalidRequestError("reasoning effort fields conflict in compact request")
        explicit_effort = cast(str | None, effort_candidates[0] if effort_candidates else None)
        is_anthropic_compact = request.url.path == "/v1/messages/compact"
        compact_options: dict[str, Any] = {
            "model": _anthropic_backend_model(body.get("model")) if is_anthropic_compact else MODEL,
            "tools": tools,
            "reasoning_effort": _request_reasoning_effort(explicit_effort),
            "responses_lite": body.get("responses_lite"),
        }
        if is_anthropic_compact:
            service_tier = _anthropic_service_tier(body)
            if service_tier is not None:
                compact_options["service_tier"] = service_tier
            text = _merge_anthropic_text(anthropic_text, body.get("text"))
            if text is not None:
                compact_options["text"] = text
        for key in (
            "previous_response_id",
            "prompt_cache_key",
            "prompt_cache_options",
            "verbosity",
        ):
            if body.get(key) is not None:
                compact_options[key] = body[key]
        if not is_anthropic_compact and body.get("service_tier") is not None:
            compact_options["service_tier"] = body["service_tier"]
        if not is_anthropic_compact and body.get("text") is not None:
            compact_options["text"] = body["text"]
        checkpoint = provider.compact_messages(messages, **compact_options)
        return JSONResponse(content={"checkpoint": checkpoint})

    # ------------------------------------------------------------------
    # CLI entry point
    # ------------------------------------------------------------------

    def main() -> None:
        import uvicorn

        uvicorn.run("codex_as_api.server:app", host=HOST, port=PORT, log_level="info")

except ImportError as _import_exc:
    # FastAPI / uvicorn not installed
    _FASTAPI_IMPORT_ERROR = _import_exc
    app = None  # type: ignore[assignment]

    def main() -> None:
        raise ImportError(
            "FastAPI and uvicorn are required to run the server. Install with: pip install 'codex-as-api[server]'"
        ) from _FASTAPI_IMPORT_ERROR
