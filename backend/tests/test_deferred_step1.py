from fastapi.testclient import TestClient

from backend.app import create_app
from backend.security import (
    SESSION_COOKIE,
    SESSION_LIFETIME_SECONDS,
    create_session_cookie,
    verify_session_cookie,
)
from backend.settings import Settings


def valid_settings(**changes):
    values = {
        "app_env": "development",
        "app_base_url": "https://appa.example.test",
        "app_password": "made-up-test-password",
        "session_secret": "made-up-test-session-secret-long-enough",
    }
    values.update(changes)
    return Settings(**values)


def test_exact_body_limit_is_accepted_and_one_byte_over_is_413(settings):
    client = TestClient(create_app(settings))
    exact = client.post(
        "/api/login",
        content=b" " * 262_144,
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    )
    over = client.post(
        "/api/login",
        content=b" " * 262_145,
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    )
    assert exact.status_code == 400
    assert exact.json()["error"]["code"] == "invalid_request"
    assert over.status_code == 413
    assert over.json()["error"]["code"] == "too_large"


def test_chunked_body_over_limit_is_413(settings):
    client = TestClient(create_app(settings))
    response = client.post(
        "/api/login",
        content=iter([b" " * 262_144, b" "]),
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_large"


def test_required_password_and_secret_boundaries_and_missing_base_url(
    monkeypatch,
):
    environment = {
        "APP_ENV": "development",
        "APP_BASE_URL": "https://appa.example.test",
        "APP_PASSWORD": "twelve-chars",
        "SESSION_SECRET": "s" * 32,
    }

    def set_environment(**overrides):
        values = {**environment, **overrides}
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    set_environment(APP_PASSWORD="p" * 11)
    assert TestClient(create_app()).post(
        "/api/login",
        json={"password": "p" * 11},
        headers={"Origin": environment["APP_BASE_URL"]},
    ).status_code == 503

    set_environment(APP_PASSWORD="p" * 12)
    accepted_password = TestClient(create_app()).post(
        "/api/login",
        json={"password": "p" * 12},
        headers={"Origin": environment["APP_BASE_URL"]},
    )
    assert accepted_password.status_code == 200

    set_environment(SESSION_SECRET="s" * 31)
    assert TestClient(create_app()).get("/api/session").status_code == 503

    set_environment(SESSION_SECRET="s" * 32)
    assert TestClient(create_app()).get("/api/session").status_code == 200

    monkeypatch.delenv("APP_BASE_URL", raising=False)
    assert TestClient(create_app()).get("/api/session").status_code == 503


def test_session_cookie_lifetime_boundary_and_max_age(settings):
    now_ms = 1_800_000_000_000
    cookie = create_session_cookie(settings, now_ms=now_ms)
    assert SESSION_LIFETIME_SECONDS == 2_592_000
    assert verify_session_cookie(
        settings,
        cookie,
        now_ms=now_ms + SESSION_LIFETIME_SECONDS * 1000 - 1,
    )
    assert not verify_session_cookie(
        settings,
        cookie,
        now_ms=now_ms + SESSION_LIFETIME_SECONDS * 1000,
    )

    response = TestClient(create_app(settings)).post(
        "/api/login",
        json={"password": settings.app_password},
        headers={"Origin": settings.app_base_url},
    )
    cookie_header = response.headers["set-cookie"].lower()
    max_age = next(
        part.strip()
        for part in cookie_header.split(";")
        if part.strip().startswith("max-age=")
    )
    assert max_age == "max-age=2592000"


def test_correctly_signed_expired_cookie_gets_401_on_protected_route(settings):
    app = create_app(settings)

    @app.get("/api/protected")
    async def protected():
        return {"ok": True}

    expired = create_session_cookie(settings, now_ms=0)
    response = TestClient(app).get(
        "/api/protected", cookies={SESSION_COOKIE: expired}
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "not_signed_in"


def test_health_contract_and_request_ids(settings):
    client = TestClient(create_app(settings))
    first = client.get("/api/health")
    second = client.get("/api/health")
    assert first.json() == {"status": "ok", "version": "2.0.0"}
    assert second.json() == {"status": "ok", "version": "2.0.0"}
    assert first.headers["x-request-id"] != second.headers["x-request-id"]


def test_unavailable_docs_methods_and_trailing_slashes_are_not_found(settings):
    client = TestClient(create_app(settings))
    responses = [
        client.get("/docs"),
        client.get("/redoc"),
        client.get("/openapi.json"),
        client.head("/api/health"),
        client.options("/api/health"),
        client.get("/api/health/"),
    ]
    for response in responses:
        assert response.status_code == 404
        if response.content:
            assert response.json()["error"]["code"] == "not_found"
        else:
            assert response.headers["x-request-id"]
