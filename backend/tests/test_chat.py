import datetime as dt
import copy
import json
import asyncio
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.agent.loop import AgentDependencies
from backend.agent.personas import DEFAULT_PERSONA_ID, list_personas
from backend.agent.prompts import FIXED_RULES, build_system_prompt
from backend.app import create_app
from backend.llm.chain import LLMResult, ProviderError
from backend.security import SESSION_COOKIE, create_session_cookie
from backend.settings import Settings


def chat_settings(**changes):
    values = {
        "app_env": "development",
        "app_base_url": "https://appa.example.test",
        "app_password": "made-up-test-password",
        "session_secret": "made-up-test-session-secret-long-enough",
        "gemini_api_key": "made-up-gemini-key",
        "groq_api_key": "made-up-groq-key",
    }
    values.update(changes)
    return Settings(**values)


def result(text="A concise answer.", *, tool_calls=None, finish_reason=None,
           provider="gemini", model="gemini-3.5-flash-lite"):
    message = SimpleNamespace(content=text, tool_calls=tool_calls or [])
    completion = SimpleNamespace(choices=[SimpleNamespace(message=message,
                                                            finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"))])
    return LLMResult(provider, model, completion, (), finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"))


def tool_call(name, arguments, call_id="call-1"):
    return SimpleNamespace(id=call_id, type="function",
                            function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=True)))


class FakeChain:
    def __init__(self, sequence=None, current=("gemini", "gemini-3.5-flash-lite")):
        self.sequence = list(sequence or [result()])
        self.index = 0
        self.current = current
        self.calls = []
        self.closed = False
        self.switches = []

    async def call(self, messages, tools, *, question_index, timeout, request_id):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(tools), question_index,
                           timeout, request_id, self.current))
        value = self.sequence[min(self.index, len(self.sequence) - 1)]
        self.index += 1
        if isinstance(value, BaseException):
            raise value
        if value.provider != self.current[0]:
            return LLMResult(self.current[0], self.current[1], value.completion, (),
                             finish_reason=value.finish_reason)
        return value

    def fail_over(self):
        if self.current[0] == "gemini":
            self.current = ("groq", "openai/gpt-oss-120b")
            self.switches.append(("gemini", "groq"))
            return self.switches[-1]
        return None

    async def close(self):
        self.closed = True


def app_with_chain(settings=None, *, chain_factory=None, clock=None, sleep=None, tool_executor=None):
    app = create_app(settings or chat_settings())
    created = []

    def factory():
        chain = chain_factory() if chain_factory else FakeChain()
        created.append(chain)
        return chain

    kwargs = {"chain_factory": factory}
    if clock is not None:
        kwargs["clock"] = clock
        app.state.request_clock = clock
    if sleep is not None:
        kwargs["sleep"] = sleep
    if tool_executor is not None:
        kwargs["tool_executor"] = tool_executor
    app.state.agent_dependencies = AgentDependencies(**kwargs)
    app.state.created_chains = created
    return app


def headers_for(settings, *, accept="text/event-stream"):
    cookie = create_session_cookie(settings)
    return {
        "Origin": settings.app_base_url,
        "Cookie": f"{SESSION_COOKIE}={cookie}",
        "Accept": accept,
    }


def post_chat(client, settings, payload, *, accept="text/event-stream"):
    return client.post("/api/chat", json=payload, headers=headers_for(settings, accept=accept))


def _events(text):
    events = []
    for record in text.strip().split("\n\n"):
        if record.startswith(":"):
            events.append(("comment", record))
            continue
        lines = record.splitlines()
        if not lines:
            continue
        events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return events


def test_options_returns_nine_sorted_names_without_persona_prompts():
    settings = chat_settings()
    app = app_with_chain(settings)
    with TestClient(app) as client:
        response = client.get("/api/options", cookies={SESSION_COOKIE: create_session_cookie(settings)})
    assert response.status_code == 200
    body = response.json()
    personas = body["personas"]
    assert len(personas) == 9
    assert [item["name"] for item in personas] == sorted((p.name for p in list_personas()), key=str.casefold)
    assert body["default_persona"] == DEFAULT_PERSONA_ID
    assert body["features"] == {"google": False, "save_to_vault": False}
    assert all(set(item) == {"id", "name"} for item in personas)
    assert all("prompt" not in item and "system_prompt" not in item for item in personas)


def test_fixed_rules_follow_each_persona_and_prompt_has_local_date_time():
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)
    for persona in list_personas():
        prompt = build_system_prompt(persona, now=now, timezone="Asia/Manila")
        assert prompt.startswith(persona.prompt.rstrip())
        assert prompt.index(persona.prompt.rstrip()) < prompt.index(FIXED_RULES)
        assert prompt.index(FIXED_RULES) < prompt.index("Current date and time:")
        assert "2026-12-13 Sunday 20:00:00" in prompt
        assert "Google connected: false" in prompt


@pytest.mark.parametrize("payload", [
    {"message": "  "},
    {"message": "q", "timezone": "Mars/NotAZone"},
    {"message": "q", "persona": "unknown-persona"},
    {"message": "q" * 8001},
    {"message": "q", "history": [{"role": "user", "content": "x"}] * 41},
    {"message": "q", "history": [{"role": "assistant", "content": "x" * 60001}]},
    {"message": "q", "extra": True},
    {"message": "q", "history": [{"role": "user", "content": "x", "sources": []}]},
    {"message": "q", "history": [{"role": "user", "content": "\ud800"}]},
    {"message": "\ud800"},
    {"message": "q", "history": [{"role": "assistant", "content": "x", "sources": [{"title": "a", "url": "file:///tmp/a"}]}]},
])
def test_invalid_chat_request_is_rejected_before_stream(payload):
    settings = chat_settings()
    app = app_with_chain(settings)
    with TestClient(app) as client:
        headers = headers_for(settings)
        headers["Content-Type"] = "application/json"
        response = client.post("/api/chat", content=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
                               headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert app.state.created_chains == []


def test_chat_stream_and_plain_json_return_same_answer_and_close_chain():
    settings = chat_settings()
    made = []

    def make_chain():
        chain = FakeChain([result("Same answer.")])
        made.append(chain)
        return chain

    app = app_with_chain(settings, chain_factory=make_chain)
    payload = {"message": "What time is it?", "timezone": "Asia/Manila"}
    with TestClient(app) as client:
        stream_response = post_chat(client, settings, payload)
        json_response = post_chat(client, settings, payload, accept="application/json")
    assert stream_response.status_code == 200
    assert stream_response.headers["content-type"].startswith("text/event-stream")
    assert stream_response.headers["x-accel-buffering"] == "no"
    events = _events(stream_response.text)
    assert [event for event, _ in events] == ["status", "answer", "done"]
    assert events[0][1] == {"text": "Thinking"}
    assert events[-1][1] == {}
    assert json_response.status_code == 200
    assert json_response.json() == events[1][1]
    assert all(chain.closed for chain in made)
    assert all(chain.calls[0][2] == 1 for chain in made)


def test_each_question_gets_a_new_chain_starting_at_gemini():
    settings = chat_settings()
    made = []

    def factory():
        chain = FakeChain([result("fresh answer")])
        made.append(chain)
        return chain

    app = app_with_chain(settings, chain_factory=factory)
    with TestClient(app) as client:
        first = post_chat(client, settings, {"message": "first"}, accept="application/json")
        second = post_chat(client, settings, {"message": "second"}, accept="application/json")
    assert first.status_code == second.status_code == 200
    assert len(made) == 2 and made[0] is not made[1]
    assert [chain.calls[0][5][0] for chain in made] == ["gemini", "gemini"]
    assert all(chain.closed for chain in made)


def test_broken_surrogates_in_tool_arguments_and_llm_text_are_safe():
    settings = chat_settings()
    malformed_call = tool_call("calculate", {"expression": "1+\ud800"})
    chain = FakeChain([result(tool_calls=[malformed_call]), result("Answer: \ud800")])
    app = app_with_chain(settings, chain_factory=lambda: chain)
    with TestClient(app) as client:
        response = post_chat(client, settings, {"message": "handle unusual text"},
                             accept="application/json")
    assert response.status_code == 200
    assert response.json()["text"] == "Answer: ?"
    tool_result = next(message for message in chain.calls[1][0] if message.get("role") == "tool")
    assert tool_result["content"] == "TOOL_ERROR: invalid tool arguments."


@pytest.mark.parametrize("failure", [429, 500, 401, 404, "timeout"])
def test_l1_gemini_failure_through_chat_emits_switch_before_answer(failure):
    from backend.llm.chain import ProviderError

    groq = result("Backup answer", provider="groq", model="openai/gpt-oss-120b")
    chain = FakeChain([ProviderError(
        {429: "rate_limited", 500: "server", 401: "auth", 404: "model_gone", "timeout": "timeout"}[failure],
        "gemini", "gemini-3.5-flash-lite", None if failure == "timeout" else failure,
    ), groq])
    app = app_with_chain(chain_factory=lambda: chain)
    with TestClient(app) as client:
        response = post_chat(client, chat_settings(), {"message": "question"})
    events = _events(response.text)
    assert [name for name, _ in events] == ["status", "switch", "answer", "done"]
    assert events[1][1] == {"from": "gemini", "to": "groq"}
    assert events[2][1]["provider"] == "groq"


def test_l4_all_provider_failures_through_chat_emits_safe_error():
    from backend.llm.chain import ProviderError

    chain = FakeChain([
        ProviderError("server", "gemini", "gemini-3.5-flash-lite", 500),
        ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429, None),
    ])
    app = app_with_chain(chain_factory=lambda: chain)
    with TestClient(app) as client:
        response = post_chat(client, chat_settings(), {"message": "question"})
    events = _events(response.text)
    assert [name for name, _ in events] == ["status", "switch", "error", "done"]
    assert events[1][1] == {"from": "gemini", "to": "groq"}
    assert events[2][1]["error"]["code"] == "llm_unavailable"
    assert "private" not in response.text


def test_p1_chat_logs_exclude_question_answer_and_tool_arguments():
    import io
    from backend.logging_utils import PrivacyFormatter

    question = "QUESTION_PRIVATE_7f21"
    tool_argument = "ARGUMENT_PRIVATE_91ac"
    answer = "ANSWER_PRIVATE_3b10"
    settings = chat_settings(gemini_api_key="FAKE_KEY_PRIVATE_0c41")
    chain = FakeChain([
        result(tool_calls=[tool_call("calculate", {"expression": tool_argument})]),
        result(answer),
    ])
    app = app_with_chain(settings, chain_factory=lambda: chain,
                         tool_executor=lambda name, arguments: "safe tool result")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(PrivacyFormatter())
    request_logger = logging.getLogger("backend.request")
    request_logger.addHandler(handler)
    try:
        with TestClient(app) as client:
            response = post_chat(client, settings, {"message": question})
    finally:
        request_logger.removeHandler(handler)
    assert response.status_code == 200
    printed = output.getvalue()
    for private_value in (question, tool_argument, answer, "FAKE_KEY_PRIVATE_0c41"):
        assert private_value not in printed
    assert "request_complete" in printed


@pytest.mark.parametrize("phase", ["llm", "tool", "wait"])
def test_stream_sends_keepalives_during_slow_work(phase, monkeypatch):
    from backend.routes import chat as chat_route
    monkeypatch.setattr(chat_route, "STREAM_KEEPALIVE_SECONDS", 0.01)
    settings = chat_settings()

    class SlowChain(FakeChain):
        def __init__(self):
            super().__init__(current=("groq", "openai/gpt-oss-120b") if phase == "wait"
                             else ("gemini", "gemini-3.5-flash-lite"))
            self.wait_pending = True

        async def call(self, *args, **kwargs):
            if phase == "wait":
                if self.wait_pending:
                    self.wait_pending = False
                    raise ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429, 0.04)
                return result("After wait", provider="groq", model="openai/gpt-oss-120b")
            if phase == "tool" and len(self.calls) == 0:
                self.calls.append(args)
                return result(tool_calls=[tool_call("calculate", {"expression": "1+1"})])
            await asyncio.sleep(0.04)
            return await super().call(*args, **kwargs)

    async def slow_executor(name, arguments):
        await asyncio.sleep(0.04)
        return "2"

    app = app_with_chain(chain_factory=SlowChain,
                         tool_executor=slow_executor if phase == "tool" else None)
    with TestClient(app) as client:
        response = post_chat(client, settings, {"message": "slow"})
    events = _events(response.text)
    assert sum(name == "comment" for name, _ in events) >= 2
    assert events[-1][0] == "done"


@pytest.mark.parametrize("japanese", [False, True], ids=["english-pages", "japanese-pages"])
def test_l3_groq_budget_with_real_prompt_and_tool_schemas(japanese):
    from backend.agent.budget import estimate_request_tokens
    from backend.llm.chain import LLMChain, ProviderError
    from backend.tools.registry import TOOL_NAMES, schemas_for
    all_tool_schemas = schemas_for(set(TOOL_NAMES))

    settings = chat_settings()
    persona = max(list_personas(), key=lambda item: len(item.prompt))
    system = build_system_prompt(
        persona,
        now=dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc),
        timezone="Asia/Manila",
        google_connected=False,
    )
    history = []
    for index in range(20):
        history.extend([
            {"role": "user", "content": f"Earlier research question {index}: " + "h" * 900},
            {"role": "assistant", "content": f"Earlier research answer {index}: " + "a" * 900},
        ])
    question = ("日本語の最新状況を調べてください。" * 90) if japanese else ("Explain the latest evidence and implications. " * 30)
    messages = [{"role": "system", "content": system}, *history,
                {"role": "user", "content": question}]
    question_index = len(messages) - 1
    page = "日本語の参考ページ本文です。重要な情報を含みます。" if japanese else "Long reference page text with relevant facts. "
    for index in range(3):
        call_id = f"page_{index}"
        messages.extend([
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "read_page", "arguments": json.dumps({"url": f"https://example.test/{index}"})},
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": (page * 3000)[:12_000]},
        ])

    captured = {}

    class FakeProvider:
        def __init__(self, name, model):
            self.name, self.model = name, model
            self.max_input_tokens = 60_000 if name == "gemini" else None

        async def complete(self, sent_messages, tools=None, **kwargs):
            if self.name == "gemini":
                captured["gemini_tools"] = copy.deepcopy(tools)
                raise ProviderError("rate_limited", "gemini", self.model, 429)
            captured["messages"] = copy.deepcopy(sent_messages)
            captured["tools"] = copy.deepcopy(tools)
            completion = SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="Budgeted response", tool_calls=[]),
                finish_reason="stop",
            )])
            return completion

        async def close(self):
            pass

    async def invoke():
        chain = LLMChain(settings, providers=[
            FakeProvider("gemini", "gemini-3.5-flash-lite"),
            FakeProvider("groq", "openai/gpt-oss-120b"),
        ])
        try:
            return await chain.complete(messages, all_tool_schemas, question_index=question_index)
        finally:
            await chain.close()

    completed = asyncio.run(invoke())
    body_size = estimate_request_tokens(captured["messages"], captured["tools"])
    print(f"L3 {'Japanese' if japanese else 'English'} Groq body: {body_size}/5800 input tokens; tools={'omitted' if captured['tools'] is None else 'included'}")
    sent_question = next(item for item in captured["messages"]
                         if item.get("role") == "user" and item.get("content") == question)
    assert completed.provider == "groq"
    assert body_size <= 5800
    assert captured["gemini_tools"] == all_tool_schemas
    assert captured["tools"] in (None, all_tool_schemas)
    assert captured["messages"][0]["content"] == system
    assert FIXED_RULES in captured["messages"][0]["content"]
    assert sent_question["content"] == question
    assert all(message.get("content") != "" for message in captured["messages"])


def test_sources_remain_out_of_llm_history_and_only_role_content_are_sent():
    settings = chat_settings()
    chain = FakeChain([result("answer")])
    app = app_with_chain(settings, chain_factory=lambda: chain)
    payload = {"message": "follow up", "history": [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer", "sources": [{"title": "Source", "url": "https://example.test", "read": True}]},
    ]}
    with TestClient(app) as client:
        response = post_chat(client, settings, payload, accept="application/json")
    sent = chain.calls[0][0]
    assert response.status_code == 200
    assert sent[1:3] == [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    assert all(set(item) == {"role", "content"} for item in sent[1:])


def test_chat_accepts_message_history_and_content_at_contract_limits():
    settings = chat_settings()
    chain = FakeChain([result("accepted")])
    app = app_with_chain(settings, chain_factory=lambda: chain)
    history = [{"role": "user" if index % 2 == 0 else "assistant",
                "content": "x" * 60000 if index == 0 else "x"}
               for index in range(40)]
    with TestClient(app) as client:
        response = post_chat(client, settings, {"message": "q" * 8000, "history": history},
                             accept="application/json")
    assert response.status_code == 200
    sent = chain.calls[0][0]
    assert len(sent) == 42
    assert sent[1]["content"] == "x" * 60000
    assert sent[-1]["content"] == "q" * 8000


def test_basic_tools_enforce_calculator_limits_and_timezone():
    from backend.tools.basic import calculate, get_current_time

    assert calculate("1450 * 0.12") == "174.0"
    assert "division by zero" in calculate("1 / 0")
    assert "limits" in calculate("9**9**9")
    assert "limits" in calculate("10**1001")
    assert "limits" in calculate("10**1000 * 10**1000")
    assert "limits" in calculate("10**1000 + 10**1000")
    assert "200 characters" in calculate("1+" + "1" * 200)
    assert "unknown timezone" in get_current_time("Mars/NotAZone")


def test_blocking_tool_runs_in_a_thread_and_timeout_stops_wait_not_thread(monkeypatch):
    import threading
    from backend.tools import registry
    monkeypatch.setattr(registry, "TOOL_TIMEOUT_SECONDS", 0.01)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocking_tool(name, arguments):
        started.set()
        release.wait()
        finished.set()
        return "done"

    async def invoke():
        outcome = await registry.execute_tool(
            "calculate", json.dumps({"expression": "1+1"}),
            default_timezone="UTC", now=dt.datetime.now(dt.timezone.utc),
            executor=blocking_tool,
        )
        assert started.is_set()
        assert outcome.failed is True
        assert "timed out" in outcome.content
        assert not finished.is_set()
        release.set()
        return outcome

    outcome = asyncio.run(invoke())
    assert started.is_set()
    assert outcome.failed is True
    assert "timed out" in outcome.content
    assert finished.wait(1)


@pytest.mark.parametrize("phase", ["llm", "tool", "wait"])
@pytest.mark.parametrize("streamed", [True, False], ids=["stream", "plain-json"])
def test_disconnect_during_llm_tool_or_wait_cancels_work_and_logs_once(phase, streamed):
    import time
    from backend.llm.chain import ProviderError

    settings = chat_settings()
    started = asyncio.Event()
    finished_close = asyncio.Event()
    counts = {"llm": 0, "tool": 0, "sleep": 0}

    class BlockingChain:
        def __init__(self):
            self.current = (("groq", "openai/gpt-oss-120b") if phase == "wait"
                            else ("gemini", "gemini-3.5-flash-lite"))

        async def call(self, messages, tools, **kwargs):
            counts["llm"] += 1
            if phase == "tool":
                return result(tool_calls=[tool_call("calculate", {"expression": "1+1"})])
            if phase == "wait":
                raise ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429, 5)
            started.set()
            await asyncio.Event().wait()

        def fail_over(self):
            return None

        async def close(self):
            finished_close.set()

    async def executor(name, arguments):
        counts["tool"] += 1
        started.set()
        await asyncio.Event().wait()

    async def sleeping(delay):
        counts["sleep"] += 1
        started.set()
        await asyncio.Event().wait()

    app = app_with_chain(settings, chain_factory=BlockingChain, tool_executor=executor, sleep=sleeping)
    payload = {"message": "test disconnect"}
    body = json.dumps(payload).encode()
    sent = []
    request_logs = []
    logger = logging.getLogger("backend.request")

    class LogHandler(logging.Handler):
        def emit(self, record):
            if record.getMessage() == "request_complete":
                request_logs.append(record.appa_fields)

    handler = LogHandler()
    logger.addHandler(handler)

    async def invoke():
        events = [{"type": "http.request", "body": body, "more_body": False}]
        async def receive():
            if events:
                return events.pop(0)
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(event):
            sent.append(event)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/api/chat", "raw_path": b"/api/chat",
            "query_string": b"", "root_path": "", "headers": [
                (b"origin", settings.app_base_url.encode()),
                (b"cookie", f"{SESSION_COOKIE}={create_session_cookie(settings)}".encode()),
                (b"accept", b"text/event-stream" if streamed else b"application/json"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ], "server": ("test", 80), "client": ("test", 1234), "app": app,
        }
        await app(scope, receive, send)

    try:
        asyncio.run(invoke())
    finally:
        logger.removeHandler(handler)
    assert finished_close.is_set()
    # Plain JSON only permits a retry-after wait on its final call. A tool
    # offering Groq call first transitions directly to that final call.
    assert counts["llm"] == (2 if phase == "wait" and not streamed else 1)
    assert counts["tool"] == (1 if phase == "tool" else 0)
    assert counts["sleep"] == (1 if phase == "wait" else 0)
    assert len(request_logs) == 1
    if streamed:
        assert sent[0]["type"] == "http.response.start"
        assert b"event: status" in b"".join(event.get("body", b"") for event in sent)
        assert not any(b"event: done" in event.get("body", b"") for event in sent)
    else:
        assert sent == []


@pytest.mark.parametrize("as_source", [True, False])
def test_r1_read_page_allows_prior_assistant_source_but_not_assistant_text(as_source):
    import httpx
    from backend.agent.loop import AgentDependencies

    settings = chat_settings()
    address = "https://source.example/article"
    history_item = {"role": "assistant", "content": "Earlier answer"}
    if as_source:
        history_item["sources"] = [{"title": "Earlier source", "url": address}]
    else:
        history_item["content"] = f"Earlier answer mentioned {address}"
    chain = FakeChain([
        result(tool_calls=[tool_call("read_page", {"url": address}, "read-prior-source")]),
        result("Finished after checking the permitted source."),
    ])
    requests = []

    def page_factory(host, ip, port):
        return httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(
            200, headers={"content-type": "text/plain; charset=utf-8"},
            content=b"Readable source text. " * 40, request=request))

    app = app_with_chain(settings, chain_factory=lambda: chain)
    app.state.agent_dependencies = AgentDependencies(
        chain_factory=lambda: chain,
        page_transport_factory=page_factory,
        dns_resolver=lambda host: ["93.184.216.34"],
    )
    with TestClient(app) as client:
        response = post_chat(client, settings, {"message": "Please read it.",
            "persona": "personal-research-analyst", "history": [history_item]})
    tool_result = next(item for item in chain.calls[1][0] if item.get("role") == "tool")
    assert (len(requests) == 1) is as_source
    assert ("didn't come from a search or from the user" not in tool_result["content"]) is as_source
    assert response.status_code == 200 and "Finished after checking" in response.text


def test_s3_save_to_inbox_is_unknown_and_tool_names_are_exact():
    from backend.tools.registry import TOOL_NAMES

    expected_names = {"search_web", "read_page", "calculate", "get_current_time",
                      "read_recent_emails", "get_calendar_events", "save_to_google_drive"}
    assert TOOL_NAMES == expected_names
    settings = chat_settings()
    chain = FakeChain([
        result(tool_calls=[tool_call("save_to_inbox", {"title": "Nope", "body": "Nope"}, "save-refusal")]),
        result("I cannot save this note through a tool."),
    ])
    app = app_with_chain(settings, chain_factory=lambda: chain)
    app.state.github_transport_factory = lambda: pytest.fail("unknown save tool must not call GitHub")
    with TestClient(app) as client:
        response = post_chat(client, settings, {"message": "Save this note.",
            "persona": "personal-research-analyst"})
    result_message = next(item for item in chain.calls[1][0] if item.get("role") == "tool")
    assert result_message["content"] == "TOOL_ERROR: unknown tool."
    assert response.status_code == 200 and "cannot save" in response.text
