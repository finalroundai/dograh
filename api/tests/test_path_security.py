import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes.auth as auth_routes
from api.routes.auth import router as auth_router
from api.services.auth import depends as auth_depends
from api.utils.path_security import PathSecurityMiddleware


def _make_guarded_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(PathSecurityMiddleware)
    app.include_router(auth_router, prefix="/api/v1")

    @app.get("/api/v1/ping")
    async def ping():
        return {"ok": True}

    return app


def _send_raw_asgi_request(
    app: FastAPI,
    *,
    method: str,
    path: str,
    raw_path: bytes,
    body: bytes = b"{}",
) -> tuple[int, bytes]:
    import asyncio

    status_holder: list[int] = []
    chunks: list[bytes] = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status_holder.append(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": raw_path,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    asyncio.run(app(scope, receive, send))
    return status_holder[0], b"".join(chunks)


def test_disable_public_signup_flag_returns_403(monkeypatch):
    monkeypatch.setattr(auth_depends, "AUTH_PROVIDER", "local")
    monkeypatch.setattr(auth_routes, "ENABLE_SIGNUP", True)
    monkeypatch.setattr(auth_routes, "DISABLE_PUBLIC_SIGNUP", True)

    client = TestClient(_make_guarded_app())
    resp = client.post(
        "/api/v1/auth/signup",
        json={"email": "u@example.com", "password": "password123", "name": "U"},
    )
    assert resp.status_code == 403
    assert resp.json() == {"detail": "Signup is disabled"}


@pytest.mark.parametrize(
    "path,raw_path",
    [
        ("/api/v1/auth/signup\n", b"/api/v1/auth/signup%0A"),
        ("/api/v1/auth/signup\r", b"/api/v1/auth/signup%0d"),
        ("/api/v1/auth/signup\x00", b"/api/v1/auth/signup%00"),
        ("/api/v1/auth/signup\t", b"/api/v1/auth/signup%09"),
        ("/api/v1/auth/signup\x7f", b"/api/v1/auth/signup%7f"),
        ("/api/v1/auth/login\n", b"/api/v1/auth/login%0a"),
        ("/api/v1/ping\n", b"/api/v1/ping%0a"),
    ],
)
def test_path_security_middleware_rejects_control_chars_with_400(
    path, raw_path, monkeypatch
):
    monkeypatch.setattr(auth_depends, "AUTH_PROVIDER", "local")
    monkeypatch.setattr(auth_routes, "ENABLE_SIGNUP", True)
    monkeypatch.setattr(auth_routes, "DISABLE_PUBLIC_SIGNUP", False)

    status, _ = _send_raw_asgi_request(
        _make_guarded_app(), method="POST", path=path, raw_path=raw_path
    )
    assert status == 400


@pytest.mark.parametrize(
    "path,raw_path",
    [
        ("/api/v1/auth/signup", b"/api/v1/auth/signup"),
        ("/api/v1/auth/SIGNUP", b"/api/v1/auth/SIGNUP"),
        ("/api/v1/auth/SignUp/", b"/api/v1/auth/SignUp/"),
        ("//api/v1/auth/signup", b"//api/v1/auth/signup"),
        ("/api/v1/auth/signup ", b"/api/v1/auth/signup%20"),
        ("/api/v1/auth/signup", b"/api/v1/auth/%73ignup"),
    ],
)
def test_signup_variants_return_403_when_public_signup_disabled(
    path, raw_path, monkeypatch
):
    monkeypatch.setattr(auth_depends, "AUTH_PROVIDER", "local")
    monkeypatch.setattr(auth_routes, "ENABLE_SIGNUP", True)
    monkeypatch.setattr(auth_routes, "DISABLE_PUBLIC_SIGNUP", True)

    status, _ = _send_raw_asgi_request(
        _make_guarded_app(), method="POST", path=path, raw_path=raw_path
    )
    assert status == 403


@pytest.mark.parametrize(
    "path,raw_path",
    [
        ("/api/v1/auth/SIGNUP", b"/api/v1/auth/SIGNUP"),
        ("/api/v1/auth/signup ", b"/api/v1/auth/signup%20"),
        ("/api/v1/auth/login ", b"/api/v1/auth/login%20"),
        ("/api/v1/auth/LOGIN", b"/api/v1/auth/LOGIN"),
        ("//api/v1/auth/login", b"//api/v1/auth/login"),
        ("/api/v1/auth/login", b"/api/v1/auth/%6cogin"),
    ],
)
def test_noncanonical_auth_path_variants_rejected_even_when_signup_enabled(
    path, raw_path, monkeypatch
):
    monkeypatch.setattr(auth_depends, "AUTH_PROVIDER", "local")
    monkeypatch.setattr(auth_routes, "ENABLE_SIGNUP", True)
    monkeypatch.setattr(auth_routes, "DISABLE_PUBLIC_SIGNUP", False)

    status, _ = _send_raw_asgi_request(
        _make_guarded_app(), method="POST", path=path, raw_path=raw_path
    )
    assert status == 400


def test_path_security_middleware_allows_normal_routes():
    client = TestClient(_make_guarded_app())
    resp = client.get("/api/v1/ping")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_health_reports_signup_disabled_when_disable_public_signup_is_true(monkeypatch):
    import api.constants as constants
    from api.routes.main import router as main_router

    monkeypatch.setattr(constants, "ENABLE_SIGNUP", True)
    monkeypatch.setattr(constants, "DISABLE_PUBLIC_SIGNUP", True)

    app = FastAPI()
    app.include_router(main_router, prefix="/api/v1")
    client = TestClient(app)

    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["signup_enabled"] is False


def test_main_app_registers_path_security_middleware():
    from api.app import app

    assert any(m.cls is PathSecurityMiddleware for m in app.user_middleware)
