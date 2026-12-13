from __future__ import annotations

import asyncio
import json
import time
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlsplit

import httpx
import httpx2
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from backend.agent.loop import AgentDependencies, run_agent
from backend.agent.personas import get_persona
from backend.app import create_app
from backend.llm.chain import LLMChain
from backend.routes.google import GOOGLE_TOKEN_URL, SCOPES
from backend.security import (GOOGLE_COOKIE, OAUTH_COOKIE, SESSION_COOKIE,
                              create_session_cookie, decrypt_google_cookie,
                              encrypt_google_cookie)
from backend.settings import Settings
from backend.tools.context import ToolContext
from backend.tools.registry import execute_tool, schemas_for
from backend.tests.test_chat import FakeChain, result


def google_settings(**overrides):
    values = dict(app_env="development", app_base_url="https://appa.example.test",
                  app_password="made-up-test-password", session_secret="made-up-test-session-secret-long-enough",
                  cookie_encryption_key=Fernet.generate_key().decode(),
                  google_client_id="fake-client-id", google_client_secret="fake-client-secret",
                  gemini_api_key="fake-gemini-key")
    values.update(overrides)
    return Settings(**values)


def auth_headers(settings, *, cookie=None):
    value = f"{SESSION_COOKIE}={create_session_cookie(settings)}"
    if cookie:
        value += f"; {cookie}"
    return {"Origin": settings.app_base_url, "Cookie": value}


def cookie_value(response, name):
    parsed = SimpleCookie()
    parsed.load(response.headers["set-cookie"])
    return parsed[name].value


def test_google_page_routes_redirect_when_signed_out_and_config_errors_redirect():
    settings = google_settings()
    client = TestClient(create_app(settings), follow_redirects=False)
    assert client.get("/api/google/connect").status_code == 302
    assert client.get("/api/google/connect").headers["location"] == settings.app_base_url + "/"
    unconfigured = google_settings(cookie_encryption_key="invalid-fernet-key")
    response = TestClient(create_app(unconfigured), follow_redirects=False).get("/api/google/connect", headers=auth_headers(unconfigured))
    assert response.status_code == 302 and response.headers["location"] == unconfigured.app_base_url + "/?google=failed"
    callback = client.get("/api/google/callback", params={"code":"private-one-time-code", "state":"state"})
    assert callback.status_code == 302 and callback.headers["location"] == settings.app_base_url + "/"


def test_google_connect_uses_pkce_offline_consent_and_encrypted_short_lived_state_cookie():
    settings = google_settings()
    client = TestClient(create_app(settings), follow_redirects=False)
    response = client.get("/api/google/connect", headers=auth_headers(settings))
    assert response.status_code == 302
    parsed = urlsplit(response.headers["location"])
    params = parse_qs(parsed.query)
    assert parsed.netloc == "accounts.google.com"
    assert params["redirect_uri"] == [settings.app_base_url + "/api/google/callback"]
    assert params["access_type"] == ["offline"] and params["prompt"] == ["consent"]
    assert params["code_challenge_method"] == ["S256"] and len(params["code_challenge"][0]) == 43
    assert params["scope"][0].split() == list(SCOPES.values())
    assert "include_granted_scopes" not in params
    oauth_cookie = cookie_value(response, OAUTH_COOKIE)
    assert params["state"] == [decrypt_google_cookie(settings, oauth_cookie)["state"]]
    assert len(oauth_cookie) < 3800
    assert response.headers["set-cookie"].lower().find("max-age=600") >= 0


def test_google_callback_checks_state_uses_code_verifier_and_stores_only_returned_scopes(caplog):
    settings = google_settings()
    app = create_app(settings)
    calls = []

    def token_handler(request):
        calls.append(request.content.decode())
        from urllib.parse import parse_qs
        form = parse_qs(request.content.decode())
        assert form["code"] == ["private-one-time-code"]
        assert form["redirect_uri"] == [settings.app_base_url + "/api/google/callback"]
        assert form["grant_type"] == ["authorization_code"]
        assert "include_granted_scopes" not in form
        return httpx.Response(200, json={"access_token": "fake-access-token",
            "refresh_token": "fake-refresh-token", "expires_in": 3600,
            "scope": SCOPES["gmail"]})

    app.state.google_http_transport_factory = lambda: httpx.MockTransport(token_handler)
    client = TestClient(app, follow_redirects=False)
    start = client.get("/api/google/connect", headers=auth_headers(settings))
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    oauth_cookie = cookie_value(start, OAUTH_COOKIE)
    oauth_data = decrypt_google_cookie(settings, oauth_cookie)
    response = client.get("/api/google/callback", params={"code": "private-one-time-code", "state": state},
                          headers=auth_headers(settings, cookie=f"{OAUTH_COOKIE}={oauth_cookie}"))
    assert response.status_code == 302 and response.headers["location"] == settings.app_base_url + "/?google=connected"
    encrypted = cookie_value(response, GOOGLE_COOKIE)
    assert len(encrypted.encode()) < 3800
    assert "fake-access-token" not in encrypted and "fake-refresh-token" not in encrypted
    assert decrypt_google_cookie(settings, encrypted) == {
        "access_token": "fake-access-token", "refresh_token": "fake-refresh-token",
        "expires_at": decrypt_google_cookie(settings, encrypted)["expires_at"],
        "scopes": [SCOPES["gmail"]],
    }
    assert cookie_value(response, OAUTH_COOKIE) == ""
    assert oauth_data["verifier"]
    assert client.get("/api/session", headers=auth_headers(settings, cookie=f"{GOOGLE_COOKIE}={encrypted}")).json() == {
        "signed_in": True, "google_connected": True}
    assert "private-one-time-code" not in caplog.text
    assert "fake-access-token" not in caplog.text and calls


def test_google_callback_rejects_missing_wrong_reused_state_and_supports_cancel():
    settings = google_settings()
    app = create_app(settings)
    app.state.google_http_transport_factory = lambda: httpx.MockTransport(
        lambda request: httpx.Response(200, json={"access_token": "not-called", "expires_in": 3600,
                                                    "scope": SCOPES["gmail"]}))
    client = TestClient(app, follow_redirects=False)
    start = client.get("/api/google/connect", headers=auth_headers(settings))
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    oauth = cookie_value(start, OAUTH_COOKIE)
    wrong = client.get("/api/google/callback", params={"code": "c", "state": "wrong"},
                       headers=auth_headers(settings, cookie=f"{OAUTH_COOKIE}={oauth}"))
    assert wrong.headers["location"].endswith("?google=failed")
    assert cookie_value(wrong, OAUTH_COOKIE) == ""
    cancel = client.get("/api/google/callback", params={"error": "access_denied", "state": state},
                        headers=auth_headers(settings, cookie=f"{OAUTH_COOKIE}={oauth}"))
    assert cancel.status_code == 302 and cancel.headers["location"].endswith("?google=cancelled")
    reused = client.get("/api/google/callback", params={"code": "c", "state": state},
                        headers=auth_headers(settings))
    assert reused.headers["location"].endswith("?google=failed")


def test_g1_signed_in_callback_without_state_fails_without_exchanging_code():
    settings = google_settings()
    app = create_app(settings)
    exchanges = []

    def token_transport():
        return httpx.MockTransport(lambda request: exchanges.append(request) or httpx.Response(
            200, json={"access_token": "fake", "expires_in": 3600, "scope": SCOPES["gmail"]},
            request=request))

    app.state.google_http_transport_factory = token_transport
    client = TestClient(app, follow_redirects=False)
    started = client.get("/api/google/connect", headers=auth_headers(settings))
    oauth = cookie_value(started, OAUTH_COOKIE)
    response = client.get("/api/google/callback?code=fake-code",
                          headers=auth_headers(settings, cookie=f"{OAUTH_COOKIE}={oauth}"))
    assert response.status_code == 302 and response.headers["location"].endswith("?google=failed")
    assert exchanges == []


def test_oversized_google_cookie_fails_without_exposing_tokens(caplog):
    settings = google_settings()
    app = create_app(settings)
    app.state.google_http_transport_factory = lambda: httpx.MockTransport(lambda request: httpx.Response(200,
        json={"access_token":"private-token-" + "x" * 5000, "refresh_token":"private-refresh",
              "expires_in":3600, "scope":SCOPES["gmail"]}, request=request))
    client = TestClient(app, follow_redirects=False)
    start = client.get("/api/google/connect", headers=auth_headers(settings))
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    oauth = cookie_value(start, OAUTH_COOKIE)
    response = client.get("/api/google/callback", params={"code":"private-code", "state":state},
                          headers=auth_headers(settings, cookie=f"{OAUTH_COOKIE}={oauth}"))
    assert response.status_code == 302 and response.headers["location"].endswith("?google=failed")
    from backend.logging_utils import PrivacyFormatter
    printed = "\n".join(PrivacyFormatter().format(record) for record in caplog.records)
    assert "private-token" not in response.text and "private-token" not in printed
    assert "private-code" not in printed and "cookie_too_large" in printed


def test_invalid_fernet_key_and_non_root_app_base_url_do_not_enable_google():
    assert not google_settings(cookie_encryption_key="bad", google_client_id="id").google_configured
    assert "APP_BASE_URL" in " ".join(google_settings(app_base_url="https://example.test/subpath").configuration_problems())
    assert "APP_BASE_URL" in " ".join(google_settings(app_base_url="https://example.test/?x=1").configuration_problems())


def test_disconnect_revokes_best_effort_and_clears_both_google_cookies():
    settings = google_settings()
    app = create_app(settings)
    revoked = []
    app.state.google_http_transport_factory = lambda: httpx.MockTransport(
        lambda request: (revoked.append(request.content.decode()) or httpx.Response(200)))
    encrypted = encrypt_google_cookie(settings, {"access_token": "fake-access-token",
        "refresh_token": "fake-refresh-token", "expires_at": int(time.time()) + 3600,
        "scopes": [SCOPES["gmail"]]})
    response = TestClient(app, follow_redirects=False).post("/api/google/disconnect",
        headers=auth_headers(settings, cookie=f"{GOOGLE_COOKIE}={encrypted}").copy())
    assert response.status_code == 200 and response.json() == {"ok": True}
    assert len(revoked) == 1 and "fake-refresh-token" in revoked[0]
    assert any("appa_google=\"\"" in header for header in response.headers.get_list("set-cookie"))
    assert any("appa_oauth=\"\"" in header for header in response.headers.get_list("set-cookie"))


def test_disconnect_clears_google_cookie_when_revocation_connection_fails():
    settings = google_settings()
    app = create_app(settings)
    def fail(request):
        raise httpx.ConnectError("private revoke response")
    app.state.google_http_transport_factory = lambda: httpx.MockTransport(fail)
    encrypted = encrypt_google_cookie(settings, {"access_token":"fake-access-token",
        "refresh_token":"fake-refresh-token", "expires_at":int(time.time()) + 3600,
        "scopes":[SCOPES["gmail"]]})
    response = TestClient(app, follow_redirects=False).post("/api/google/disconnect",
        headers=auth_headers(settings, cookie=f"{GOOGLE_COOKIE}={encrypted}"))
    assert response.status_code == 200
    assert any("appa_google=\"\"" in header for header in response.headers.get_list("set-cookie"))


class _Execute:
    def __init__(self, value): self.value = value
    def execute(self): return self.value


class _GoogleFixture:
    def __init__(self): self.calls = []; self.created = []; self.calendar_items = []
    def users(self): return self
    def messages(self): return self
    def list(self, **kwargs): self.calls.append(("list", kwargs)); return _Execute({"messages": [{"id": "m1"}], "items": self.calendar_items})
    def get(self, **kwargs): self.calls.append(("get", kwargs)); return _Execute({"payload": {"headers": [
        {"name": "From", "value": "sender@example.test"}, {"name": "Subject", "value": "Topic"}]}})
    def events(self): return self
    def files(self): return self
    def create(self, **kwargs): self.created.append(kwargs); return _Execute({"id": "f1", "name": kwargs["body"]["name"]})


def test_google_tools_use_metadata_limits_scopes_and_new_files_only():
    settings = google_settings()
    gmail_service = _GoogleFixture()
    calendar_service = _GoogleFixture()
    calendar_service.calendar_items = [{"start": {"dateTime":"2026-12-14T09:00:00Z"}, "summary":"Planning"}]
    drive_service = _GoogleFixture()
    services = {"gmail": gmail_service, "calendar": calendar_service, "drive": drive_service}
    tokens = {"access_token": "fake", "scopes": list(SCOPES.values())}
    context = ToolContext(settings, "r_google1", "UTC", google_tokens=tokens,
                          google_service_factory=lambda api, creds: services[api])
    async def run():
        mail = await execute_tool("read_recent_emails", '{"max_results":2}', default_timezone="UTC",
                                  now=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), context=context)
        events = await execute_tool("get_calendar_events", '{"max_results":3}', default_timezone="UTC",
                                    now=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), context=context)
        drive = await execute_tool("save_to_google_drive", json.dumps({"filename":"note.txt", "content":"hello"}),
                                   default_timezone="UTC", now=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), context=context)
        bad_name = await execute_tool("save_to_google_drive", json.dumps({"filename":"../note.txt", "content":"hello"}),
                                      default_timezone="UTC", now=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), context=context)
        return mail, events, drive, bad_name
    mail, events, drive, bad_name = asyncio.run(run())
    assert json.loads(mail.content) == [{"sender":"sender@example.test", "subject":"Topic"}]
    assert gmail_service.calls[0][1] == {"userId":"me", "q":"is:unread", "maxResults":2}
    assert gmail_service.calls[1][1]["format"] == "metadata"
    assert gmail_service.calls[1][1]["metadataHeaders"] == ["From", "Subject"]
    assert json.loads(events.content) == [{"start":"2026-12-14T09:00:00Z", "title":"Planning"}]
    assert drive_service.created[0]["body"]["name"] == "note.txt"
    assert bad_name.failed
    assert {schema["function"]["name"] for schema in schemas_for()} == {"search_web", "read_page", "calculate", "get_current_time"}


def test_g5_google_tool_limits_and_api_errors_are_safe(caplog):
    from types import SimpleNamespace
    from backend.logging_utils import PrivacyFormatter
    settings = google_settings()
    tokens = {"access_token":"fake-access", "scopes":list(SCOPES.values())}
    service = _GoogleFixture()
    context = ToolContext(settings, "r_googleerr", "UTC", google_tokens=tokens,
        google_service_factory=lambda api, creds: service)
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    async def invalid_calls():
        return [
            await execute_tool("read_recent_emails", '{"max_results":11}', default_timezone="UTC", now=now, context=context),
            await execute_tool("get_calendar_events", '{"max_results":21}', default_timezone="UTC", now=now, context=context),
            await execute_tool("save_to_google_drive", json.dumps({"filename":"x" * 121, "content":"a"}), default_timezone="UTC", now=now, context=context),
            await execute_tool("save_to_google_drive", json.dumps({"filename":"large.txt", "content":"a" * (200 * 1024 + 1)}), default_timezone="UTC", now=now, context=context),
        ]
    invalid = asyncio.run(invalid_calls())
    assert all(outcome.failed for outcome in invalid)
    assert not service.calls and not service.created

    class FailedList(_GoogleFixture):
        def list(self, **kwargs):
            raise RuntimeError("PRIVATE_GOOGLE_PROVIDER_ERROR")
    failing_context = ToolContext(settings, "r_googleerr", "UTC", google_tokens=tokens,
        google_service_factory=lambda api, creds: FailedList())
    outcome = asyncio.run(execute_tool("read_recent_emails", "{}", default_timezone="UTC", now=now,
                                       context=failing_context))
    printed = "\n".join(PrivacyFormatter().format(record) for record in caplog.records)
    assert outcome.failed and "Google service could not complete" in outcome.content
    assert "PRIVATE_GOOGLE_PROVIDER_ERROR" not in printed and "fake-access" not in printed


def test_google_tool_schemas_follow_granted_scopes_and_concurrent_chats_are_isolated(settings):
    app = create_app(google_settings())
    chains = []

    def make_chain():
        chain = FakeChain([result("ok")])
        chains.append(chain)
        return chain

    app.state.agent_dependencies = AgentDependencies(chain_factory=make_chain)
    configured = app.state.settings
    session = create_session_cookie(configured)
    expires = int(time.time()) + 3600
    gmail = encrypt_google_cookie(configured, {"access_token":"a", "refresh_token":"r",
        "expires_at":expires, "scopes":[SCOPES["gmail"]]})
    drive = encrypt_google_cookie(configured, {"access_token":"b", "refresh_token":"s",
        "expires_at":expires, "scopes":[SCOPES["drive"]]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def post(cookie):
                return await client.post("/api/chat", json={"message":"hello"}, headers={
                    "Origin": configured.app_base_url,
                    "Cookie": f"{SESSION_COOKIE}={session}; {GOOGLE_COOKIE}={cookie}",
                    "Accept":"application/json"})
            return await asyncio.gather(post(gmail), post(drive))
    responses = asyncio.run(run())
    assert [response.status_code for response in responses] == [200, 200]
    offered = [{schema["function"]["name"] for schema in chain.calls[0][1]} for chain in chains]
    assert any("read_recent_emails" in names and "save_to_google_drive" not in names for names in offered)
    assert any("save_to_google_drive" in names and "read_recent_emails" not in names for names in offered)


def test_groq_copy_replaces_long_google_drive_content_without_mutating_original():
    from backend.llm.chain import _groq_safe_copy
    original = [{"role":"assistant", "tool_calls":[{"id":"d1", "type":"function", "function":{
        "name":"save_to_google_drive", "arguments":json.dumps({"filename":"a.txt", "content":"PRIVATE-DRIVE-CONTENT" + "x" * 400})}}]}]
    sanitized = _groq_safe_copy(original)
    assert "PRIVATE-DRIVE-CONTENT" not in json.dumps(sanitized)
    assert "PRIVATE-DRIVE-CONTENT" in json.dumps(original)
    assert "[Drive content omitted for backup model.]" in json.dumps(sanitized)


def test_google_clients_are_built_per_call_without_discovery_cache(monkeypatch):
    import googleapiclient.discovery
    captured = []
    monkeypatch.setattr(googleapiclient.discovery, "build",
                        lambda *args, **kwargs: captured.append((args, kwargs)) or object())
    from backend.tools.google import _client
    context = ToolContext(google_settings(), "r_client1", "UTC",
        google_tokens={"access_token":"fake-access", "refresh_token":"fake-refresh", "scopes":[SCOPES["gmail"]]})
    _client("gmail", context)
    _client("gmail", context)
    assert len(captured) == 2
    assert captured[0][1]["cache_discovery"] is False
    assert captured[0][1]["credentials"].token == "fake-access"
    assert captured[0][1]["credentials"] is not captured[1][1]["credentials"]


def test_google_data_marks_used_google_and_keeps_search_offered():
    from backend.tests.test_chat import tool_call
    configured = google_settings(groq_api_key="fake-groq-key")
    service = _GoogleFixture()
    tokens = {"access_token":"fake", "scopes":[SCOPES["gmail"]]}
    chain = FakeChain([result(tool_calls=[tool_call("read_recent_emails", {}, "email1")]),
                       result("I found one email.")])
    async def run():
        return await run_agent(settings=configured, message="Check email then research this", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_google2",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                google_service_factory=lambda api, creds: service), google_tokens=tokens)
    answer = asyncio.run(run())
    assert answer["used_google"] is True
    offered = {schema["function"]["name"] for schema in chain.calls[1][1]}
    assert "search_web" in offered and "read_recent_emails" in offered


def test_uvicorn_access_logging_is_disabled_for_oauth_query_strings():
    import logging
    from backend.logging_utils import configure_logging
    configure_logging()
    assert logging.getLogger("uvicorn.access").disabled is True


def test_chat_refreshes_google_before_stream_and_clears_cookie_after_rejected_refresh():
    settings = google_settings()
    app = create_app(settings)
    refresh_calls = []
    mode = {"reject": False}

    def google_handler(request):
        refresh_calls.append(request.content.decode())
        if mode["reject"]:
            return httpx.Response(400, json={"error":"invalid_grant"}, request=request)
        return httpx.Response(200, json={"access_token":"fresh-fake-token", "expires_in":3600}, request=request)

    app.state.google_http_transport_factory = lambda: httpx.MockTransport(google_handler)
    def llm_handler(request):
        body = json.loads(request.content)
        return httpx2.Response(200, json={"id":"fake", "object":"chat.completion", "created":1,
            "model":body["model"], "choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}, request=request)
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: LLMChain(settings,
        http_clients={"gemini":httpx2.AsyncClient(transport=httpx2.MockTransport(llm_handler))}))
    expired = encrypt_google_cookie(settings, {"access_token":"old-token", "refresh_token":"refresh-secret",
        "expires_at":int(time.time()) + 120, "scopes":[SCOPES["gmail"]]})
    client = TestClient(app, follow_redirects=False)
    headers = auth_headers(settings, cookie=f"{GOOGLE_COOKIE}={expired}")
    response = client.post("/api/chat", json={"message":"hello"}, headers={**headers,"Accept":"application/json"})
    assert response.status_code == 200 and response.json()["text"] == "hello"
    new_cookie = cookie_value(response, GOOGLE_COOKIE)
    assert decrypt_google_cookie(settings, new_cookie)["access_token"] == "fresh-fake-token"
    assert refresh_calls and "refresh-secret" in refresh_calls[0]
    mode["reject"] = True
    rejected = client.post("/api/chat", json={"message":"hello"}, headers={**headers,"Accept":"text/event-stream"})
    assert rejected.status_code == 200
    assert any("appa_google=\"\"" in header for header in rejected.headers.get_list("set-cookie"))
    assert "refresh-secret" not in rejected.text
    assert "event: answer" in rejected.text and rejected.text.endswith("event: done\ndata: {}\n\n")
    session_only = client.get("/api/session", headers={"Cookie":f"{SESSION_COOKIE}={create_session_cookie(settings)}"})
    assert session_only.json() == {"signed_in":True, "google_connected":False}

