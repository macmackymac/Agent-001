import time

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.security import (
    SESSION_COOKIE,
    SESSION_LIFETIME_SECONDS,
    create_session_cookie,
)
from backend.settings import Settings


def test_login_sets_signed_http_only_session_cookie(client, settings):
    response = client.post(
        "/api/login",
        json={"password": settings.app_password},
        headers={"Origin": settings.app_base_url},
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    cookie = response.cookies.get(SESSION_COOKIE)
    assert cookie
    assert "." in cookie
    assert "httponly" in response.headers["set-cookie"].lower()
    assert "samesite=lax" in response.headers["set-cookie"].lower()
    assert f"max-age={SESSION_LIFETIME_SECONDS}" in response.headers[
        "set-cookie"
    ].lower()
    assert client.get("/api/session").json() == {
        "signed_in": True,
        "google_connected": False,
    }


def test_session_cookie_is_secure_in_production():
    settings = Settings(
        app_env="production",
        app_base_url="https://appa.example.test",
        app_password="made-up-test-password",
        session_secret="made-up-test-session-secret-long-enough",
    )
    client = TestClient(create_app(settings))
    response = client.post(
        "/api/login",
        json={"password": settings.app_password},
        headers={"Origin": settings.app_base_url},
    )
    assert response.status_code == 200
    assert "; secure" in response.headers["set-cookie"].lower()


def test_wrong_password_waits_at_least_800ms(client, settings):
    started = time.monotonic()
    response = client.post(
        "/api/login",
        json={"password": "made-up-wrong-password"},
        headers={"Origin": settings.app_base_url},
    )
    elapsed = time.monotonic() - started
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "wrong_password"
    assert elapsed >= 0.8


def test_logout_clears_all_auth_cookies(client, settings):
    response = client.post(
        "/api/logout",
        headers={"Origin": settings.app_base_url},
        cookies={
            SESSION_COOKIE: "made-up",
            "appa_google": "made-up",
            "appa_oauth": "made-up",
        },
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    cookie_headers = response.headers.get_list("set-cookie")
    assert len(cookie_headers) == 3
    for name in (SESSION_COOKIE, "appa_google", "appa_oauth"):
        matching = next(value for value in cookie_headers if value.startswith(name))
        assert "max-age=0" in matching.lower()


def test_changing_password_or_secret_invalidates_existing_session(settings):
    old_cookie = create_session_cookie(settings)
    for changed in (
        Settings(
            app_env=settings.app_env,
            app_base_url=settings.app_base_url,
            app_password="different-test-password",
            session_secret=settings.session_secret,
        ),
        Settings(
            app_env=settings.app_env,
            app_base_url=settings.app_base_url,
            app_password=settings.app_password,
            session_secret="different-made-up-session-secret-value",
        ),
    ):
        app = create_app(changed)

        @app.get("/api/protected")
        async def protected():
            return {"ok": True}

        response = TestClient(app).get(
            "/api/protected", cookies={SESSION_COOKIE: old_cookie}
        )
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "not_signed_in"


def test_session_cookie_rejects_altered_and_expired_values(client, settings):
    valid = create_session_cookie(settings)
    altered = valid[:-1] + ("0" if valid[-1] != "0" else "1")
    expired = create_session_cookie(settings, now_ms=0)
    for value in (altered, expired):
        response = client.get(
            "/api/session", cookies={SESSION_COOKIE: value}
        )
        assert response.status_code == 200
        assert response.json()["signed_in"] is False


def test_session_endpoint_reports_false_when_signed_out(client):
    response = client.get("/api/session")
    assert response.status_code == 200
    assert response.json() == {
        "signed_in": False,
        "google_connected": False,
    }
