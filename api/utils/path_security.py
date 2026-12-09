"""ASGI middleware for request path hygiene and auth-route bypass prevention.

Python's ``re`` engine lets ``$`` match before a trailing ``\\n``; Starlette's
compiled route regexes can therefore match paths like ``/api/v1/auth/signup%0A``
even when an upstream reverse proxy only blocks exact ``/api/v1/auth/signup``.
This middleware rejects control characters (raw or percent-encoded) on every
request and blocks whitespace, case, and duplicate-slash bypass variants on
authentication routes at the application layer.
"""

from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

# Percent-encoded ASCII control characters (%00-%1f, %7f).
_ENCODED_CTRL_RE = re.compile(rb"%(?:[01][0-9a-fA-F]|7[fF])")
_PASSWORD_AUTH_SUFFIXES = ("/auth/signup", "/auth/login")
_SIGNUP_SUFFIX = "/auth/signup"


def path_has_control_chars(path: str, raw_path: bytes = b"") -> bool:
    """Return True if *path* or *raw_path* contains raw or encoded control bytes."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        return True
    if raw_path:
        if any(b < 0x20 or b == 0x7F for b in raw_path):
            return True
        if _ENCODED_CTRL_RE.search(raw_path):
            return True
    return False


def _normalize_for_auth_match(path: str) -> str:
    collapsed = re.sub(r"/+", "/", path)
    segments = [
        seg.strip().lower() for seg in collapsed.split("/") if seg.strip() != ""
    ]
    return "/" + "/".join(segments)


def is_signup_path_variant(path: str) -> bool:
    """Return True if *path* targets the signup endpoint under any case/whitespace/slash variant."""
    norm = _normalize_for_auth_match(path)
    return norm == _SIGNUP_SUFFIX or norm == f"/api/v1{_SIGNUP_SUFFIX}"


def is_password_auth_path_variant(path: str) -> bool:
    """Return True if *path* targets login or signup under any case/whitespace/slash variant."""
    norm = _normalize_for_auth_match(path)
    return any(
        norm == suffix or norm == f"/api/v1{suffix}"
        for suffix in _PASSWORD_AUTH_SUFFIXES
    )


def has_auth_path_whitespace_or_noncanonical_variant(path: str) -> bool:
    """Return True if an auth route carries whitespace padding or non-canonical casing/slashes."""
    if not is_password_auth_path_variant(path):
        return False
    canonical = _normalize_for_auth_match(path)
    return path != canonical


async def _send_json_error(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status: int,
    detail: str,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class PathSecurityMiddleware:
    """Reject control characters in request paths and normalize-guard auth routes."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type in ("http", "websocket"):
            path = scope.get("path", "") or ""
            raw_path = scope.get("raw_path") or b""

            if path_has_control_chars(path, raw_path):
                if scope_type == "http":
                    await _send_json_error(send, 400, "Invalid request path")
                else:
                    await send({"type": "websocket.close", "code": 1008})
                return

            if scope_type == "http" and is_password_auth_path_variant(path):
                from api.routes import auth as auth_routes
                from api.services.auth import depends as auth_depends

                # Reject signup across any case/whitespace/slash variant when disabled
                # (while preserving 404 when local email/password auth is inactive).
                if is_signup_path_variant(path):
                    if auth_depends.AUTH_PROVIDER != "local":
                        await _send_json_error(send, 404, "Not found")
                        return
                    if not auth_routes.is_signup_enabled():
                        await _send_json_error(send, 403, "Signup is disabled")
                        return

                # Reject whitespace-padded, percent-encoded, or non-canonical case/slash
                # variants on auth paths so path normalization mismatches cannot bypass
                # upstream ACLs or route guards.
                if (
                    has_auth_path_whitespace_or_noncanonical_variant(path)
                    or b"%" in raw_path
                ):
                    await _send_json_error(send, 400, "Invalid request path")
                    return

        await self.app(scope, receive, send)
