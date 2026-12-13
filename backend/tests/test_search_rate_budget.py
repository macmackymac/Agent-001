from __future__ import annotations

import datetime as dt
import json

import httpx
import httpx2
from fastapi.testclient import TestClient

from backend.agent.loop import AgentDependencies
from backend.agent.personas import list_personas
from backend.agent.budget import estimate_request_tokens
from backend.app import create_app
from backend.llm.chain import LLMChain
from backend.security import SESSION_COOKIE, create_session_cookie
from backend.settings import Settings


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.sleeps = []

    def __call__(self):
        return self.value

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += seconds


class SharedGroqLimit:
    def __init__(self, clock, seed_tokens=0):
        self.clock = clock
        self.entries = [(clock(), seed_tokens, "seed")] if seed_tokens else []
        self.accepted = []
        self.attempted = []

    def accept(self, tokens, kind):
        now = self.clock()
        self.entries = [entry for entry in self.entries if now - entry[0] < 60]
        used = sum(entry[1] for entry in self.entries)
        if used + tokens <= 8000:
            self.attempted.append((now, tokens, kind, True))
            self.entries.append((now, tokens, kind))
            self.accepted.append((now, tokens, kind))
            return True, None
        self.attempted.append((now, tokens, kind, False))
        needed = used + tokens - 8000
        freed = 0
        retry_after = 60.0
        for timestamp, value, _ in sorted(self.entries):
            freed += value
            if freed >= needed:
                retry_after = max(0.0, timestamp + 60 - now)
                break
        return False, retry_after


def budget_settings():
    return Settings(
        app_env="development",
        app_base_url="https://appa.example.test",
        app_password="made-up-test-password",
        session_secret="made-up-test-session-secret-long-enough",
        gemini_api_key="made-up-gemini-key",
        groq_api_key="made-up-groq-key",
        groq_max_request_tokens=7000,
    )


def openai_response(request, *, message, finish="stop"):
    body = json.loads(request.content)
    return httpx2.Response(200, json={
        "id": "fake-completion", "object": "chat.completion", "created": 1,
        "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }, request=request)


def tool_message(name, args, call_id):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }]}


def make_budget_app(*, scenario, seed_tokens=0):
    clock = FakeClock()
    limiter = SharedGroqLimit(clock, seed_tokens)
    settings = budget_settings()
    gemini_calls = []
    groq_calls = []
    search_calls = []

    def gemini_handler(request):
        body = json.loads(request.content)
        gemini_calls.append(body)
        if scenario in {"429", "plain"}:
            return httpx2.Response(429, headers={"retry-after": "5"},
                json={"error": {"message": "private fake Gemini error text"}}, request=request)
        if scenario in {"timeout", "seed"}:
            clock.value += 60
            raise httpx2.ReadTimeout("private fake Gemini timeout", request=request)
        if scenario == "gemini-search-page-fails":
            if len(gemini_calls) == 1:
                return openai_response(request, message=tool_message(
                    "search_web", {"query": "latest evidence"}, "gemini-search"), finish="tool_calls")
            if len(gemini_calls) == 2:
                return openai_response(request, message=tool_message(
                    "read_page", {"url": "https://source.example/article"}, "gemini-page"), finish="tool_calls")
            return httpx2.Response(500, json={"error": {"message": "private Gemini server text"}}, request=request)
        return httpx2.Response(500, request=request)

    def groq_handler(request):
        body = json.loads(request.content)
        size = estimate_request_tokens(body["messages"], body.get("tools")) + 1200
        accepted, retry_after = limiter.accept(size, "answer")
        groq_calls.append((body, size, accepted))
        if not accepted:
            return httpx2.Response(429, headers={"retry-after": str(retry_after)},
                json={"error": {"message": "private fake Groq rate limit text"}}, request=request)
        accepted_index = sum(item[2] for item in groq_calls) - 1
        search_succeeded = any(kind == "search" for _, _, kind in limiter.accepted)
        if accepted_index == 0 and not search_succeeded:
            return openai_response(request, message=tool_message(
                "search_web", {"query": "latest evidence"}, "groq-search"), finish="tool_calls")
        if accepted_index == 1 and search_succeeded:
            return openai_response(request, message=tool_message(
                "read_page", {"url": "https://source.example/article"}, "groq-page"), finish="tool_calls")
        return openai_response(request, message={"role": "assistant",
            "content": "Evidence found at https://source.example/article."})

    def search_handler(request):
        accepted, retry_after = limiter.accept(4800, "search")
        search_calls.append((json.loads(request.content), accepted))
        if not accepted:
            return httpx.Response(429, headers={"retry-after": str(retry_after)},
                                  text="private fake Groq search error text", request=request)
        return httpx.Response(200, json={"choices": [{"message": {
            "content": "Verified fake search summary.",
            "executed_tools": [{"search_results": {"results": [
                {"url": "https://source.example/article", "title": "Source", "text": "A snippet"}
            ]}}],
        }}]}, request=request)

    page_body = b"The page supports the evidence. " * 30

    def page_factory(host, ip, port):
        return httpx.MockTransport(lambda request: httpx.Response(200,
            headers={"content-type": "text/plain; charset=utf-8"}, content=page_body, request=request))

    app = create_app(settings)
    app.state.request_clock = clock
    app.state.agent_dependencies = AgentDependencies(
        chain_factory=lambda: LLMChain(settings, http_clients={
            "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(gemini_handler)),
            "groq": httpx2.AsyncClient(transport=httpx2.MockTransport(groq_handler)),
        }),
        clock=clock,
        sleep=clock.sleep,
        wall_clock=lambda: dt.datetime(2026, 12, 13, 12, tzinfo=dt.timezone.utc),
        search_transport_factory=lambda: httpx.MockTransport(search_handler),
        page_transport_factory=page_factory,
        dns_resolver=lambda host: ["93.184.216.34"],
    )
    persona = max(list_personas(), key=lambda item: len(item.prompt))
    history = [{"role": "user" if index % 2 == 0 else "assistant",
                "content": f"Earlier conversation {index}: " + ("x" * 800)}
               for index in range(40)]
    payload = {"message": "Find the latest evidence and read its source page before answering.",
               "history": history, "persona": persona.id, "timezone": "UTC"}
    return app, settings, clock, limiter, gemini_calls, groq_calls, search_calls, payload


def post_question(app, settings, payload, *, plain=False):
    with TestClient(app) as client:
        return client.post("/api/chat", json=payload, headers={
            "Origin": settings.app_base_url,
            "Cookie": f"{SESSION_COOKIE}={create_session_cookie(settings)}",
            "Accept": "application/json" if plain else "text/event-stream",
        })


def report_budget(label, clock, limiter):
    print(f"{label}: Groq attempts={[(kind, tokens, accepted) for _, tokens, kind, accepted in limiter.attempted]} "
          f"accepted={[(kind, tokens) for _, tokens, kind in limiter.accepted]} "
          f"wait_seconds={clock.sleeps} elapsed={clock.value}")


def test_l5_b_gemini_timeout_still_answers_within_240_seconds():
    app, settings, clock, limiter, gemini, groq, searches, payload = make_budget_app(scenario="timeout")
    response = post_question(app, settings, payload)
    assert response.status_code == 200
    assert clock.value <= 240
    assert response.text.endswith("data: {}\n\n")
    assert "answer" in response.text
    assert clock.sleeps
    assert all(tokens <= 7000 for _, tokens, kind in limiter.accepted if kind != "seed")
    report_budget("L5(b)", clock, limiter)


def test_l5_c_existing_7000_token_usage_expires_while_gemini_times_out():
    app, settings, clock, limiter, gemini, groq, searches, payload = make_budget_app(
        scenario="seed", seed_tokens=7000)
    response = post_question(app, settings, payload)
    assert response.status_code == 200
    assert clock.value <= 240
    assert response.text.endswith("data: {}\n\n") and "answer" in response.text
    assert limiter.accepted[0][2] == "answer"
    report_budget("L5(c)", clock, limiter)


def test_l5_d_plain_json_finishes_with_at_most_one_final_wait():
    app, settings, clock, limiter, gemini, groq, searches, payload = make_budget_app(scenario="plain")
    response = post_question(app, settings, payload, plain=True)
    assert response.status_code == 200
    assert clock.value <= 100
    assert response.json()["text"]
    assert len(clock.sleeps) <= 1
    report_budget("L5(d)", clock, limiter)


def test_l5_longest_persona_currently_cannot_complete_search_and_page_under_165_second_gate():
    app, settings, clock, limiter, gemini, groq, searches, payload = make_budget_app(scenario="429")
    response = post_question(app, settings, payload)
    assert response.status_code == 200
    assert clock.value <= 240
    assert response.text.endswith("data: {}\n\n")
    # This documents the pending persona-size prerequisite: search runs, but
    # the next page-offering Groq call cannot wait and still meet the 165s gate.
    assert len(searches) == 2 and searches[0][1] is False and searches[1][1] is True
    assert any(kind == "answer" for _, _, kind, _ in limiter.attempted)
    assert not any(item.get("role") == "tool" and "PAGE CONTENT" in str(item.get("content"))
                   for body, _, _ in groq for item in body["messages"])
    report_budget("L5(a) pending persona size", clock, limiter)


def test_l6_gemini_searches_reads_then_fails_and_groq_waits_for_final():
    app, settings, clock, limiter, gemini, groq, searches, payload = make_budget_app(
        scenario="gemini-search-page-fails")
    response = post_question(app, settings, payload)
    assert response.status_code == 200
    assert clock.value <= 240
    assert response.text.endswith("data: {}\n\n")
    assert "event: switch" in response.text and '"to":"groq"' in response.text
    assert len(searches) == 1 and searches[0][1] is True
    assert clock.sleeps
    assert response.text.count("PAGE CONTENT") == 0
    report_budget("L6", clock, limiter)
