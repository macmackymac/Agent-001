import re
import time

from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app import create_app
from backend.security import SESSION_COOKIE, create_session_cookie
from backend.settings import Settings


def assert_error_contract(response, status_code, code):
    assert response.status_code == status_code
    assert set(response.json()) == {"error"}
    error = response.json()["error"]
    assert set(error) == {"code", "message", "request_id"}
    assert error["code"] == code
    assert isinstance(error["message"], str) and error["message"]
    assert re.fullmatch(r"r_[a-z0-9]{6}", error["request_id"])
    assert response.headers["x-request-id"] == error["request_id"]
    assert response.headers["cache-control"] == "no-store"


def configured_settings(**changes):
    values = {
        "app_env": "development",
        "app_base_url": "https://appa.example.test",
        "app_password": "made-up-test-password",
        "session_secret": "made-up-test-session-secret-long-enough",
    }
    values.update(changes)
    return Settings(**values)


def add_protected_routes(app):
    @app.get("/api/protected")
    async def protected_get():
        return {"ok": True}

    @app.post("/api/protected")
    async def protected_post(payload: dict):
        return payload

    @app.get("/api/failure")
    async def failure():
        raise RuntimeError("made-up-private-test-value")

    @app.get("/api/raised-405")
    async def raised_method_error():
        raise StarletteHTTPException(status_code=405, detail="private detail")

    @app.get("/api/raised-other")
    async def raised_other_error():
        raise StarletteHTTPException(status_code=401, detail="private detail")


def test_non_ascii_configured_password_logs_in_and_bad_passwords_are_delayed():
    settings = configured_settings(app_password="秘密のパスワードです秘密")
    client = TestClient(create_app(settings))
    success = client.post(
        "/api/login",
        json={"password": settings.app_password},
        headers={"Origin": settings.app_base_url},
    )
    assert success.status_code == 200

    wrong_client = TestClient(create_app(configured_settings()))
    for password in ("pässwörd", "パスワード", "\ud800"):
        started = time.monotonic()
        if password == chr(0xD800):
            response = wrong_client.post(
                "/api/login",
                content=b'{"password":"\\ud800"}',
                headers={
                    "Origin": "https://appa.example.test",
                    "Content-Type": "application/json",
                },
            )
        else:
            response = wrong_client.post(
                "/api/login",
                json={"password": password},
                headers={"Origin": "https://appa.example.test"},
            )
        elapsed = time.monotonic() - started
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "wrong_password"
        assert elapsed >= 0.8


def test_latin1_non_ascii_cookie_signature_is_rejected(settings):
    app = create_app(settings)
    add_protected_routes(app)
    client = TestClient(app)
    expiry = str(int(time.time() * 1000) + 60_000)
    raw_cookie = f"{SESSION_COOKIE}={expiry}.".encode("ascii") + b"\xe9" * 64

    protected = client.get(
        "/api/protected",
        headers=[(b"cookie", raw_cookie)],
    )
    session = client.get(
        "/api/session",
        headers=[(b"cookie", raw_cookie)],
    )
    assert protected.status_code == 401
    assert protected.json()["error"]["code"] == "not_signed_in"
    assert session.status_code == 200
    assert session.json()["signed_in"] is False


def test_invalid_utf8_body_uses_contract_error_response(client, settings):
    response = client.post(
        "/api/login",
        content=b"\xff",
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    )
    assert_error_contract(response, 400, "invalid_request")


def test_http_exception_handler_never_exposes_detail(settings):
    app = create_app(settings)
    add_protected_routes(app)
    response = TestClient(app).get(
        "/api/raised-405",
        cookies={
            SESSION_COOKIE: create_session_cookie(settings),
        },
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert "private detail" not in response.text

    response = TestClient(app).get(
        "/api/raised-other",
        cookies={
            SESSION_COOKIE: create_session_cookie(settings),
        },
    )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal"
    assert "private detail" not in response.text


def test_settings_secret_fields_are_hidden_from_repr_and_str():
    settings = Settings(
        app_env="development",
        app_base_url="https://appa.example.test",
        app_password="secret-password-test-value",
        session_secret="secret-session-test-value-0123456789",
        cookie_encryption_key="secret-cookie-key-test-value",
        gemini_api_key="secret-gemini-key-test-value",
        groq_api_key="secret-groq-key-test-value",
        google_client_secret="secret-google-client-test-value",
        appa_inbox_token="secret-github-token-test-value",
    )
    rendered = repr(settings) + str(settings)
    for secret in (
        "secret-password-test-value",
        "secret-session-test-value-0123456789",
        "secret-cookie-key-test-value",
        "secret-gemini-key-test-value",
        "secret-groq-key-test-value",
        "secret-google-client-test-value",
        "secret-github-token-test-value",
    ):
        assert secret not in rendered


def test_blank_environment_values_use_defaults_but_secrets_are_not_stripped(
    monkeypatch,
):
    names = {
        "APP_ENV": "production",
        "APP_BASE_URL": "",
        "APP_PASSWORD": "",
        "SESSION_SECRET": "",
        "COOKIE_ENCRYPTION_KEY": "",
        "GEMINI_API_KEY": "",
        "GEMINI_MODEL": "gemini-3.5-flash-lite",
        "GROQ_API_KEY": "",
        "GROQ_MODEL": "openai/gpt-oss-120b",
        "GROQ_SEARCH_MODEL": "openai/gpt-oss-120b",
        "GROQ_MAX_REQUEST_TOKENS": "7000",
        "GOOGLE_CLIENT_ID": "",
        "GOOGLE_CLIENT_SECRET": "",
        "APPA_INBOX_REPO": "",
        "APPA_INBOX_TOKEN": "",
        "APPA_INBOX_FOLDER": "selftest/inbox",
    }
    for name, default in names.items():
        monkeypatch.setenv(name, "   ")
    settings = Settings.from_env()
    for attribute, expected in (
        ("app_env", "production"),
        ("app_base_url", ""),
        ("app_password", ""),
        ("session_secret", ""),
        ("cookie_encryption_key", ""),
        ("gemini_api_key", ""),
        ("gemini_model", "gemini-3.5-flash-lite"),
        ("groq_api_key", ""),
        ("groq_model", "openai/gpt-oss-120b"),
        ("groq_search_model", "openai/gpt-oss-120b"),
        ("groq_max_request_tokens", 7000),
        ("google_client_id", ""),
        ("google_client_secret", ""),
        ("appa_inbox_repo", ""),
        ("appa_inbox_token", ""),
        ("appa_inbox_folder", "selftest/inbox"),
    ):
        assert getattr(settings, attribute) == expected

    monkeypatch.setenv("APP_PASSWORD", "  password with edges  ")
    monkeypatch.setenv("SESSION_SECRET", "  secret with edges and length  ")
    settings = Settings.from_env()
    assert settings.app_password == "  password with edges  "
    assert settings.session_secret == "  secret with edges and length  "


def test_error_contract_is_consistent_for_all_contract_statuses(settings):
    app = create_app(settings)
    add_protected_routes(app)
    client = TestClient(app)
    valid_cookie = {SESSION_COOKIE: create_session_cookie(settings)}
    oversized = b"not-json" * (32 * 1024 + 1)

    responses = [
        (
            client.post(
                "/api/login",
                content=b"\xff",
                headers={
                    "Origin": settings.app_base_url,
                    "Content-Type": "application/json",
                },
            ),
            400,
            "invalid_request",
        ),
        (client.get("/api/protected"), 401, "not_signed_in"),
        (
            client.post(
                "/api/login",
                json={"password": settings.app_password},
                headers={"Origin": "https://foreign.example.test"},
            ),
            403,
            "bad_origin",
        ),
        (client.get("/api/no-such-route"), 404, "not_found"),
        (
            client.post(
                "/api/protected",
                content=oversized,
                headers={
                    "Origin": settings.app_base_url,
                    "Content-Type": "application/json",
                },
                cookies=valid_cookie,
            ),
            413,
            "too_large",
        ),
        (
            client.get("/api/failure", cookies=valid_cookie),
            500,
            "internal",
        ),
        (
            TestClient(
                create_app(
                    Settings(
                        app_env="development",
                        app_base_url="",
                        app_password="",
                        session_secret="",
                    )
                )
            ).get("/api/session"),
            503,
            "not_configured",
        ),
    ]
    for response, status_code, code in responses:
        assert_error_contract(response, status_code, code)


def test_preflight_check_order_for_multiple_simultaneous_failures(settings):
    app = create_app(settings)
    add_protected_routes(app)
    client = TestClient(app)
    valid_cookie = {SESSION_COOKIE: create_session_cookie(settings)}
    oversized_invalid_body = b"\xff" * (256 * 1024 + 1)

    unavailable_client = TestClient(
        create_app(
            Settings(
                app_env="development",
                app_base_url="",
                app_password="",
                session_secret="",
            )
        )
    )
    assert unavailable_client.get("/unknown").status_code == 404
    assert unavailable_client.post(
        "/api/login",
        json={"password": "wrong"},
        headers={"Origin": "https://foreign.example.test"},
    ).status_code == 503

    assert client.post(
        "/api/protected",
        content=oversized_invalid_body,
        headers={
            "Origin": "https://foreign.example.test",
            "Content-Type": "application/json",
        },
    ).status_code == 403
    assert client.post(
        "/api/protected",
        content=oversized_invalid_body,
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
    ).status_code == 401
    assert client.post(
        "/api/protected",
        content=oversized_invalid_body,
        headers={
            "Origin": settings.app_base_url,
            "Content-Type": "application/json",
        },
        cookies=valid_cookie,
    ).status_code == 413


def test_localhost_origin_is_allowed_only_in_development():
    settings = configured_settings(app_env="development")
    response = TestClient(create_app(settings)).post(
        "/api/login",
        json={"password": settings.app_password},
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 200

    production = configured_settings(app_env="production")
    response = TestClient(create_app(production)).post(
        "/api/login",
        json={"password": production.app_password},
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "bad_origin"

def test_fastapi_telemetry_flags_are_explicitly_disabled(settings):
    app = create_app(settings)
    assert app._telemetry["tracing"] is False
    assert app._telemetry["metrics"] is False
    assert app._telemetry["logs"] is False
