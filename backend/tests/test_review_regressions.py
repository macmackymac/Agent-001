from __future__ import annotations

import asyncio
import datetime as dt
import ipaddress
import json
import logging
import socket
import threading
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from backend.agent.loop import AgentDependencies, run_agent
from backend.agent.personas import get_persona
from backend.app import create_app
from backend.errors import AppError
from backend.llm.chain import LLMChain, ProviderError
from backend.routes.google import GOOGLE_TOKEN_URL
from backend.routes.chat import ChatInput, ChatResponse
from backend.security import GOOGLE_COOKIE, SESSION_COOKIE, create_session_cookie, encrypt_google_cookie
from backend.settings import Settings
from backend.tests.test_chat import FakeChain, chat_settings, headers_for, result, tool_call
from backend.tests.test_google import google_settings, auth_headers
from backend.tests.test_notes import note_settings, note_headers
from backend.tools.basic import calculate
from backend.tools.context import ToolContext
from backend.tools.read_page import _public_ip, canonical_url, read_page, user_urls
from backend.tools.registry import execute_tool


def test_review_empty_gemini_replies_switch_to_real_groq_before_answer():
    settings = chat_settings()
    seen = []

    def response(request, text, finish="stop"):
        body = json.loads(request.content)
        seen.append((request.url.host, body))
        return httpx2.Response(200, json={"id": "fake", "object": "chat.completion", "created": 1,
            "model": body["model"], "choices": [{"index": 0,
                "message": {"role": "assistant", "content": text}, "finish_reason": finish}]}, request=request)

    def gemini(request):
        return response(request, "   \n")

    def groq(request):
        return response(request, "Groq recovered the answer.")

    app = create_app(settings)
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: LLMChain(settings, http_clients={
        "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(gemini)),
        "groq": httpx2.AsyncClient(transport=httpx2.MockTransport(groq)),
    }))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "hello"}, headers=headers_for(settings, accept="application/json"))
    assert response.status_code == 200
    assert response.json()["text"] == "Groq recovered the answer."
    assert any(host == "api.groq.com" for host, _ in seen)
    assert "   \n" != response.json()["text"]


def test_review_tool_surrogates_nested_json_and_huge_integer_are_invalid_not_failures():
    async def check(raw):
        return await execute_tool("calculate", raw, default_timezone="UTC",
            now=dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc))

    invalid = [
        '{"expression":"\\ud800"}',
        '{"x":' * 1100 + "0" + "}" * 1100,
        '{"expression":' + "9" * 5000 + '}',
        "",
    ]
    outcomes = [asyncio.run(check(raw)) for raw in invalid]
    assert all("invalid tool arguments" in item.content and not item.counts_as_failure for item in outcomes)
    assert calculate("2+2") == "4"  # The question can continue after malformed tool arguments.


def test_review_lone_surrogate_tool_name_is_safe_and_does_not_disable_tools():
    malformed = SimpleNamespace(id="bad", type="function", function=SimpleNamespace(name="\ud800", arguments="{}"))
    chain = FakeChain([result(tool_calls=[malformed]), result("Still answering.")])
    async def go():
        return await run_agent(settings=chat_settings(), message="continue", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_badname",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
    answer = asyncio.run(go())
    assert answer["text"] == "Still answering."
    assert "invalid tool arguments" in next(item["content"] for item in chain.calls[1][0] if item.get("role") == "tool")


def test_review_real_chain_roundtrips_hostile_tool_arguments_as_safe_tool_errors():
    settings = chat_settings()
    requests = []
    tool_calls = [
        {"id": "surrogate-name", "type": "function", "function": {"name": "\ud800", "arguments": "{}"}},
        {"id": "surrogate-args", "type": "function", "function": {"name": "calculate", "arguments": '{"expression":"\\ud800"}'}},
        {"id": "deep", "type": "function", "function": {"name": "calculate", "arguments": '{"x":' * 1100 + "0" + "}" * 1100}},
        {"id": "huge", "type": "function", "function": {"name": "calculate", "arguments": '{"expression":' + "9" * 5000 + '}'}},
        {"id": "empty", "type": "function", "function": {"name": "get_current_time", "arguments": ""}},
    ]
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "Question completed."}
            finish = "stop"
        response_payload = {"id": "fake", "object": "chat.completion", "created": 1,
            "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return httpx2.Response(200, content=json.dumps(response_payload, ensure_ascii=True).encode("ascii"),
                               headers={"content-type": "application/json"}, request=request)
    app = create_app(settings)
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: LLMChain(settings,
        http_clients={"gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(handler))}))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "continue"},
                               headers=headers_for(settings, accept="application/json"))
    assert response.status_code == 200
    assert response.json()["text"] == "Question completed."
    results = [item for item in requests[1]["messages"] if item.get("role") == "tool"]
    assert len(results) == 5
    assert all("invalid tool arguments" in item["content"] for item in results[:4])


def test_review_answer_citation_with_japanese_suffix_matches_real_search_source():
    settings = chat_settings()
    llm_calls = []
    def llm(request):
        body = json.loads(request.content)
        llm_calls.append(body)
        if len(llm_calls) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "search-jp", "type": "function",
                "function": {"name": "search_web", "arguments": '{"query":"latest evidence"}'}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "Evidence: https://source.example/articleを読んで。"}
            finish = "stop"
        payload = {"id": "fake", "object": "chat.completion", "created": 1,
                   "model": body["model"], "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return httpx2.Response(200, content=json.dumps(payload, ensure_ascii=True).encode("ascii"),
                               headers={"content-type": "application/json"}, request=request)
    def search(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Found it.",
            "executed_tools": [{"search_results": {"results": [
                {"url": "https://source.example/article", "title": "Evidence source"}]}}]}}]}, request=request)
    app = create_app(settings)
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: LLMChain(settings,
        http_clients={"gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(llm))}),
        search_transport_factory=lambda: httpx.MockTransport(search))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "Find evidence."},
                               headers=headers_for(settings, accept="application/json"))
    assert response.status_code == 200
    assert response.json()["sources"] == [{"title": "Evidence source",
        "url": "https://source.example/article", "read": False}]


def test_review_tool_work_stops_at_final_reserve():
    clock_value = [0.0]

    class Clock:
        def __call__(self):
            return clock_value[0]

        async def sleep(self, seconds):
            clock_value[0] += seconds

    class AdvancesBeforeTool(FakeChain):
        async def call(self, *args, **kwargs):
            value = await super().call(*args, **kwargs)
            if len(self.calls) == 1:
                clock_value[0] = 194.0
            return value

    chain = AdvancesBeforeTool([result(tool_calls=[tool_call("calculate", {"expression": "1+1"})]),
                                result("Final answer")])
    invoked = []

    async def executor(name, args):
        invoked.append(name)
        await asyncio.sleep(1.1)
        clock_value[0] += 19.9
        return "done"

    async def go():
        return await run_agent(settings=chat_settings(), message="continue", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_reserve",
            dependencies=AgentDependencies(chain_factory=lambda: chain, tool_executor=executor,
                clock=Clock(), sleep=Clock().sleep,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))

    answer = asyncio.run(go())
    assert invoked == ["calculate"]
    assert answer["text"] == "Final answer"
    assert clock_value[0] < 195


def test_review_gemini_hiding_search_does_not_set_incomplete():
    clock = [140.0]

    class FixedClock:
        def __call__(self): return clock[0]
        async def sleep(self, seconds): clock[0] += seconds

    chain = FakeChain([result("Complete")])
    async def go():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_inc",
            dependencies=AgentDependencies(chain_factory=lambda: chain, clock=FixedClock(),
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)),
            started_at=0, streamed=True)
    answer = asyncio.run(go())
    assert answer["text"] == "Complete"
    assert answer["incomplete"] is False
    offered_names = {schema["function"]["name"] for schema in chain.calls[0][1]}
    assert "search_web" not in offered_names


def test_review_plain_json_groq_429_then_complete_final_answer_is_not_incomplete():
    model = "openai/gpt-oss-120b"
    chain = FakeChain([
        result(tool_calls=[tool_call("calculate", {"expression": "1+1"})], provider="groq", model=model),
        ProviderError("rate_limited", "groq", model, 429, 2),
        result("Complete plain JSON answer", provider="groq", model=model),
    ], current=("groq", model))
    async def go():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_json429",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)), streamed=False)
    answer = asyncio.run(go())
    assert answer["text"] == "Complete plain JSON answer"
    assert answer["incomplete"] is False


@pytest.mark.parametrize("retry_after", [None, 66.0])
def test_review_groq_unusable_429_is_not_retried_and_usable_429_without_tools_goes_final(retry_after):
    no_retry = FakeChain([ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429, retry_after)],
                         current=("groq", "openai/gpt-oss-120b"))
    async def run_chain(chain):
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_groq429",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
    with pytest.raises(AppError):
        asyncio.run(run_chain(no_retry))
    assert len(no_retry.calls) == 1
    final = FakeChain([result(tool_calls=[tool_call("read_page", {"url": "https://example.test"})],
                              provider="groq", model="openai/gpt-oss-120b"),
                       ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429, 3),
                       result("Final after wait", provider="groq", model="openai/gpt-oss-120b")],
                      current=("groq", "openai/gpt-oss-120b"))
    async def run_final():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_groq429",
            dependencies=AgentDependencies(chain_factory=lambda: final, tool_executor=lambda *_: "page text",
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
    answer = asyncio.run(run_final())
    assert answer["text"] == "Final after wait"
    assert len(final.calls) == 3


def test_review_lone_surrogate_callback_state_redirects_safely():
    settings = google_settings()
    app = create_app(settings)
    oauth_cookie = encrypt_google_cookie(settings, {"state": "expected", "expires_at": 9999999999,
        "verifier": "fake-verifier"})
    headers = auth_headers(settings, cookie=f"appa_oauth={oauth_cookie}")
    response = TestClient(app, follow_redirects=False).get("/api/google/callback?state=%C3%A9", headers=headers)
    assert response.status_code == 302
    assert response.headers["location"] == settings.app_base_url + "/?google=failed"


def test_review_close_failure_does_not_discard_completed_answer(caplog):
    class CloseFails(FakeChain):
        async def close(self):
            raise RuntimeError("private close failure")
    chain = CloseFails([result("Finished answer")])
    async def go():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_close",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
    assert asyncio.run(go())["text"] == "Finished answer"
    assert "private close failure" not in caplog.text


def test_review_receive_exception_in_plain_json_does_not_become_false_timeout(monkeypatch):
    import backend.routes.chat as chat_route
    monkeypatch.setattr(chat_route, "JSON_QUESTION_LIMIT_SECONDS", 0.2)

    class SlowChain(FakeChain):
        async def call(self, *args, **kwargs):
            await asyncio.sleep(0.04)
            return await super().call(*args, **kwargs)

    settings = chat_settings()
    response = ChatResponse(payload=ChatInput(message="hello"), settings=settings,
        dependencies=AgentDependencies(chain_factory=lambda: SlowChain([result("Finished")]),
            clock=lambda: 0,
            wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)),
        request_id="r_receive", started_at=0, streamed=False, metrics=SimpleNamespace())
    sent = []
    async def receive():
        raise RuntimeError("private receive failure")
    async def send(event):
        sent.append(event)
    asyncio.run(response._send_json({}, receive, send))
    assert sent[0]["status"] == 200
    assert json.loads(sent[1]["body"])["text"] == "Finished"


def test_review_final_length_with_tool_calls_never_returns_partial_tool_request():
    partial = result("Let me search", tool_calls=[tool_call("search_web", {"query": "x"})], finish_reason="length")
    chain = FakeChain([partial, result("Complete answer")])
    async def go():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_length",
            dependencies=AgentDependencies(chain_factory=lambda: chain,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
    answer = asyncio.run(go())
    assert answer["text"] == "Complete answer"
    assert answer["incomplete"] is True


def test_review_final_tool_requests_are_called_once_per_provider_then_fail():
    tool_only = result("", tool_calls=[tool_call("calculate", {"expression": "2+2"})])
    tool_rounds = [result(tool_calls=[tool_call("calculate", {"expression": f"{index}+1"})])
                   for index in range(8)]
    chain = FakeChain(tool_rounds + [tool_only, tool_only, tool_only])
    with pytest.raises(AppError):
        async def go():
            return await run_agent(settings=chat_settings(), message="hello", history=[],
                persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_finaltools",
                dependencies=AgentDependencies(chain_factory=lambda: chain,
                    wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)))
        asyncio.run(go())
    assert len(chain.calls) == 10


def test_review_plain_json_question_has_a_100_second_budget():
    import backend.routes.chat as chat_route
    assert getattr(chat_route, "JSON_QUESTION_LIMIT_SECONDS", None) == 100.0


def test_review_plain_json_stops_after_its_question_deadline(monkeypatch):
    import backend.routes.chat as chat_route
    monkeypatch.setattr(chat_route, "JSON_QUESTION_LIMIT_SECONDS", 0.01)
    settings = chat_settings()
    class NeverReturns(FakeChain):
        async def call(self, *args, **kwargs):
            await asyncio.Event().wait()
    response = ChatResponse(payload=ChatInput(message="hello"), settings=settings,
        dependencies=AgentDependencies(chain_factory=lambda: NeverReturns(), clock=lambda: 0,
            wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)),
        request_id="r_json_deadline", started_at=0, streamed=False, metrics=SimpleNamespace())
    sent = []
    async def receive():
        await asyncio.Event().wait()
    async def send(event): sent.append(event)
    asyncio.run(response._send_json({}, receive, send))
    assert sent[0]["status"] == 503
    assert json.loads(sent[1]["body"])["error"]["code"] == "llm_unavailable"


def test_review_printed_logs_for_provider_failure_hide_private_text(caplog, capsys):
    from backend.logging_utils import configure_logging
    from backend.tests.test_llm_chain import llm_settings
    secret = "this private fake provider failure must never print"
    def fail(request):
        raise httpx2.ConnectError(secret, request=request)
    async def go():
        chain = LLMChain(llm_settings(groq_api_key=""), http_clients={
            "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(fail))})
        try:
            with pytest.raises(AppError):
                await chain.complete([{"role": "user", "content": secret}], question_index=0)
        finally:
            await chain.close()
    configure_logging()
    asyncio.run(go())
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().err


def test_review_page_decode_and_extraction_run_off_event_loop(monkeypatch):
    import backend.tools.read_page as reader
    event_thread = threading.get_ident()
    extraction_threads = []
    original = reader._extract
    original_decode = reader._decode
    decode_threads = []
    def capture(*args):
        extraction_threads.append(threading.get_ident())
        return original(*args)
    def capture_decode(*args):
        decode_threads.append(threading.get_ident())
        return original_decode(*args)
    monkeypatch.setattr(reader, "_extract", capture)
    monkeypatch.setattr(reader, "_decode", capture_decode)
    url = "https://93.184.216.34/article"
    context = ToolContext(settings=chat_settings(), request_id="r_thread", timezone="UTC",
        allowed_urls={canonical_url(url)}, page_transport_factory=lambda *_: httpx.MockTransport(
            lambda request: httpx.Response(200, text="<html><title>Title</title><body>Useful article content.</body></html>",
                headers={"content-type": "text/html; charset=utf-8"}, request=request)))
    outcome = asyncio.run(read_page(url, context))
    assert not outcome.failed
    assert extraction_threads and extraction_threads[0] != event_thread
    assert decode_threads and decode_threads[0] != event_thread


def test_review_page_extraction_is_inside_page_timeout(monkeypatch):
    import backend.tools.read_page as reader
    monkeypatch.setattr(reader, "PAGE_TIMEOUT_SECONDS", 0.02)
    def slow_extract(*args):
        import time
        time.sleep(0.2)
        return "Title", "late extraction"
    monkeypatch.setattr(reader, "_extract", slow_extract)
    url = "https://93.184.216.34/slow"
    context = ToolContext(settings=chat_settings(), request_id="r_extract_timeout", timezone="UTC",
        allowed_urls={canonical_url(url)}, page_transport_factory=lambda *_: httpx.MockTransport(
            lambda request: httpx.Response(200, text="<html><title>Title</title></html>",
                headers={"content-type": "text/html; charset=utf-8"}, request=request)))
    async def invoke():
        started = __import__("time").perf_counter()
        outcome = await read_page(url, context)
        return outcome, __import__("time").perf_counter() - started
    outcome, elapsed = asyncio.run(invoke())
    assert outcome.failed and "timed out" in outcome.content
    assert elapsed < 0.15


@pytest.mark.parametrize("remaining,expected_search,provider", [
    (109.9, False, "gemini"), (110.1, True, "gemini"),
    (164.9, False, "groq"), (165.1, True, "groq"),
])
def test_review_search_schema_boundaries(remaining, expected_search, provider, monkeypatch):
    import backend.agent.loop as agent_loop
    schema = [{"type": "function", "function": {"name": "search_web"}}]
    monkeypatch.setattr(agent_loop, "schemas_for", lambda enabled=None: schema if "search_web" in enabled else [])
    clock = lambda: 240.0 - remaining
    model = "openai/gpt-oss-120b" if provider == "groq" else "gemini-3.5-flash-lite"
    chain = FakeChain([result("Answer", provider=provider, model=model)], current=(provider, model))
    async def go():
        return await run_agent(settings=chat_settings(), message="hello", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_groq_boundary",
            dependencies=AgentDependencies(chain_factory=lambda: chain, clock=clock,
                wall_clock=lambda: dt.datetime(2026, 12, 13, tzinfo=dt.timezone.utc)), started_at=0)
    answer = asyncio.run(go())
    offered = bool(chain.calls[0][1] and any(
        item["function"]["name"] == "search_web" for item in chain.calls[0][1]))
    assert offered is expected_search
    assert answer["incomplete"] is False


def test_review_network_block_covers_asyncio_connect_calls(monkeypatch):
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(AssertionError, match="real network"):
            loop.run_until_complete(asyncio.open_connection("203.0.113.4", 443))
    finally:
        loop.close()


def test_review_summary_keeps_nonempty_body_longer_than_prompt_target():
    settings = note_settings()
    body = "x" * 2501

    def handler(request):
        payload = json.loads(request.content)
        return httpx2.Response(200, json={"id": "fake", "object": "chat.completion", "created": 1,
            "model": payload["model"], "choices": [{"index": 0, "message": {"role": "assistant",
                "content": json.dumps({"title": "Finding", "body": body})}, "finish_reason": "stop"}]}, request=request)
    app = create_app(settings)
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: LLMChain(settings,
        http_clients={"gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(handler))}))
    response = TestClient(app).post("/api/notes/draft", json={"question": "Q", "answer": "A", "mode": "summary"},
                                    headers=note_headers(settings))
    assert response.status_code == 200
    assert response.json()["fallback"] is False
    assert response.json()["body"] == body


@pytest.mark.parametrize("failure", [500, 503, "timeout"])
def test_review_temporary_google_refresh_failure_keeps_cookie_and_disables_google_tools(failure):
    settings = google_settings()
    tokens = {"access_token": "fake-expired", "refresh_token": "fake-refresh", "expires_at": 1,
              "scopes": list(__import__("backend.routes.google", fromlist=["SCOPES"]).SCOPES.values())}
    encrypted = encrypt_google_cookie(settings, tokens)
    app = create_app(settings)
    def refresh_handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("private temporary failure", request=request)
        return httpx.Response(failure, json={"error": "temporary_failure"}, request=request)
    app.state.google_http_transport_factory = lambda: httpx.MockTransport(refresh_handler)
    chain = FakeChain([result("No Google tools on temporary failure.")])
    app.state.agent_dependencies = AgentDependencies(chain_factory=lambda: chain)
    headers = {**headers_for(settings, accept="application/json"),
               "Cookie": f"{SESSION_COOKIE}={create_session_cookie(settings)}; {GOOGLE_COOKIE}={encrypted}"}
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "hello"}, headers=headers)
    assert response.status_code == 200
    assert chain.calls[0][1] is None or all(
        schema["function"]["name"] not in {"read_recent_emails", "get_calendar_events", "save_to_google_drive"}
        for schema in (chain.calls[0][1] or []))
    assert not any("appa_google=\"\"" in value for value in response.headers.get_list("set-cookie"))


def test_review_site_local_ipv6_is_not_public():
    assert _public_ip(ipaddress.ip_address("fec0::1")) is False


@pytest.mark.parametrize("text,expected", [
    ("https://example.com/a。", {"https://example.com/a"}),
    ("https://example.com/aを読んで", {"https://example.com/a"}),
    ("https://example.com/a、https://example.com/b", {"https://example.com/a", "https://example.com/b"}),
    ("https://example.com/a）", {"https://example.com/a"}),
    ("https://example.com/a**|", {"https://example.com/a"}),
])
def test_review_url_extraction_stops_before_japanese_text_and_punctuation(text, expected):
    assert user_urls(text) == expected


def test_review_zero_to_zero_is_one():
    assert calculate("0**0") == "1"
