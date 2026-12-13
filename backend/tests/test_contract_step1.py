from fastapi.testclient import TestClient

from backend.app import create_app
from backend.security import SESSION_COOKIE, create_session_cookie
from backend.settings import Settings


def configured_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("APP_BASE_URL", "https://appa.example.test")
    monkeypatch.setenv("APP_PASSWORD", "made-up-test-password")
    monkeypatch.setenv(
        "SESSION_SECRET", "made-up-test-session-secret-long-enough"
    )


def test_a1_protected_route_rejects_missing_altered_and_expired_sessions(
    settings,
):
    app = create_app(settings)

    @app.get("/api/protected")
    async def protected():
        return {"ok": True}

    client = TestClient(app)
    values = (
        None,
        "altered.invalid",
        "1." + "0" * 64,
    )
    for value in values:
        cookies = {} if value is None else {SESSION_COOKIE: value}
        response = client.get("/api/protected", cookies=cookies)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "not_signed_in"


def test_a2_missing_or_short_app_password_and_secret_lock_routes(
    monkeypatch,
):
    configured_env(monkeypatch)
    app = create_app()
    client = TestClient(app)
    for name, value in (
        ("APP_PASSWORD", None),
        ("APP_PASSWORD", "short"),
        ("SESSION_SECRET", None),
        ("SESSION_SECRET", "short"),
    ):
        configured_env(monkeypatch)
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
        client = TestClient(create_app())
        health = client.get("/api/health")
        protected = client.get("/api/session")
        assert health.status_code == 200
        assert protected.status_code == 503
        assert protected.json()["error"]["code"] == "not_configured"


def test_a2_every_registered_route_is_locked_when_required_app_setting_is_missing(monkeypatch):
    configured_env(monkeypatch)
    routes = [
        ("GET", "/api/health"), ("GET", "/api/session"), ("GET", "/api/options"),
        ("POST", "/api/login"), ("POST", "/api/logout"), ("POST", "/api/chat"),
        ("GET", "/api/google/connect"), ("GET", "/api/google/callback"),
        ("POST", "/api/google/disconnect"), ("POST", "/api/notes/draft"), ("POST", "/api/notes"),
    ]
    for setting, value in (("APP_BASE_URL", None), ("APP_PASSWORD", "short"),
                           ("SESSION_SECRET", "short")):
        configured_env(monkeypatch)
        if value is None:
            monkeypatch.delenv(setting, raising=False)
        else:
            monkeypatch.setenv(setting, value)
        with TestClient(create_app()) as client:
            for method, path in routes:
                response = client.request(method, path, json={} if method == "POST" else None)
                if path == "/api/health":
                    assert response.status_code == 200
                else:
                    assert response.status_code == 503, (setting, path, response.text)
                    assert response.json()["error"]["code"] == "not_configured"


def test_a4_login_and_logout_reject_missing_or_foreign_origin(client):
    for path, body in (
        ("/api/login", {"password": "made-up-test-password"}),
        ("/api/logout", {}),
    ):
        for headers in ({}, {"Origin": "https://foreign.example.test"}):
            response = client.post(path, json=body, headers=headers)
            assert response.status_code == 403
            assert response.json()["error"]["code"] == "bad_origin"


def test_a4_all_post_routes_reject_missing_origin_before_session_or_validation(settings):
    paths = ("/api/login", "/api/logout", "/api/chat", "/api/google/disconnect",
             "/api/notes/draft", "/api/notes")
    with TestClient(create_app(settings)) as client:
        for path in paths:
            response = client.post(path, json={})
            assert response.status_code == 403, (path, response.text)
            assert response.json()["error"]["code"] == "bad_origin"


def test_a5_unknown_login_field_uses_contract_error_format(client, settings):
    response = client.post(
        "/api/login",
        json={"password": settings.app_password, "unexpected": True},
        headers={"Origin": settings.app_base_url},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert response.json()["error"]["request_id"].startswith("r_")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"] == response.json()["error"][
        "request_id"
    ]


def test_a5_every_step1_response_has_no_store_and_request_id(client):
    for response in (
        client.get("/api/health"),
        client.get("/api/session"),
        client.post(
            "/api/login",
            json={"password": "made-up-test-password"},
            headers={"Origin": "https://appa.example.test"},
        ),
        client.post(
            "/api/logout", headers={"Origin": "https://appa.example.test"}
        ),
    ):
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-request-id"].startswith("r_")


def test_a6_test_routes_and_wrong_methods_return_contract_404(client):
    for response in (
        client.get("/api/test/ping"),
        client.get("/api/login"),
    ):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"


def test_body_limit_runs_before_request_validation(settings):
    client = TestClient(create_app(settings))
    response = client.post(
        "/api/login",
        content=b" " * (256 * 1024 + 1),
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_large"

def test_a5_internal_error_is_sanitized_and_keeps_standard_headers(settings):
    app = create_app(settings)

    @app.get("/api/failure")
    async def failure():
        raise RuntimeError("made-up-private-test-value")

    response = TestClient(app).get(
        "/api/failure",
        cookies={
            SESSION_COOKIE: create_session_cookie(settings),
        },
    )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal"
    assert "made-up-private-test-value" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"] == response.json()["error"][
        "request_id"
    ]
