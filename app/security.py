"""
API Authentication, Rate Limiting & Pure-ASGI Hardening Middlewares
===================================================================
Pure ASGI middlewares avoid Starlette `BaseHTTPMiddleware`'s known SSE streaming
buffering bugs while keeping request overhead minimal.
"""

import asyncio
from collections import deque
import hmac
import json
import re
import time
import uuid

from fastapi import Depends, Header, HTTPException, Request, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings
from app.logging_config import request_id_ctx

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{1,64}$")


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Constant-time API key comparison prevents timing side-channel attacks."""
    expected = settings.app_api_key.get_secret_value()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


class InMemoryRateLimiter:
    """
    Async sliding-window rate limiter with bounded memory.
    For multi-worker/multi-pod deployments, swap this class for Redis.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        max_tracked_ips: int = 10_000,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._max_tracked_ips = max_tracked_ips
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self._window_seconds

        async with self._lock:
            if client_key not in self._buckets and len(self._buckets) >= self._max_tracked_ips:
                oldest_key = next(iter(self._buckets))
                del self._buckets[oldest_key]

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0


async def enforce_rate_limit(request: Request) -> None:
    limiter: InMemoryRateLimiter = request.app.state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = await limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Retry later.",
            headers={"Retry-After": str(retry_after)},
        )


class _PayloadTooLargeError(Exception):
    """Internal control-flow signal raised when streamed body exceeds byte cap."""


class RequestSizeLimitMiddleware:
    """Pure-ASGI body size guard protecting against both Content-Length and chunked DoS."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, val in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    if int(val.decode("ascii")) > self.max_bytes:
                        await self._send_json(
                            send,
                            413,
                            "payload_too_large",
                            f"Request body exceeds limit of {self.max_bytes} bytes.",
                        )
                        return
                except ValueError:
                    await self._send_json(
                        send, 400, "invalid_content_length", "Invalid Content-Length header."
                    )
                    return

        bytes_received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal bytes_received
            msg = await receive()
            if msg["type"] == "http.request":
                bytes_received += len(msg.get("body", b""))
                if bytes_received > self.max_bytes:
                    raise _PayloadTooLargeError()
            return msg

        async def tracked_send(msg: Message) -> None:
            nonlocal response_started
            if msg["type"] == "http.response.start":
                response_started = True
            await send(msg)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _PayloadTooLargeError:
            if not response_started:
                await self._send_json(
                    send,
                    413,
                    "payload_too_large",
                    f"Request body exceeds limit of {self.max_bytes} bytes.",
                )

    async def _send_json(
        self, send: Send, status_code: int, error_code: str, message: str
    ) -> None:
        body = json.dumps(
            {
                "error_code": error_code,
                "message": message,
                "request_id": request_id_ctx.get(),
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class SecurityAndRequestIDMiddleware:
    """Assigns sanitized `X-Request-ID` in `ContextVar` and sets hardened security headers."""

    _SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
        (b"cache-control", b"no-store"),
    ]

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming_id = ""
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-request-id":
                candidate = v.decode("latin-1", errors="ignore").strip()
                if _SAFE_REQ_ID_RE.match(candidate):
                    incoming_id = candidate
                break

        req_id = incoming_id or uuid.uuid4().hex
        token = request_id_ctx.set(req_id)

        async def send_with_headers(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                headers = list(msg.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                headers.append((b"x-request-id", req_id.encode("ascii")))
                for h_name, h_val in self._SECURITY_HEADERS:
                    if h_name not in existing:
                        headers.append((h_name, h_val))
                msg = {**msg, "headers": headers}
            await send(msg)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            request_id_ctx.reset(token)