import asyncio
import datetime as dt

import pytest

from backend.agent.loop import AgentDependencies, AgentMetrics, run_agent
from backend.agent.personas import get_persona
from backend.errors import AppError
from backend.llm.chain import ProviderError
from backend.tools.registry import schemas_for
from backend.tests.test_chat import FakeChain, chat_settings, result, tool_call


FIXED_NOW = dt.datetime(2026, 12, 13, 8, 0, tzinfo=dt.timezone.utc)


class FakeClock:
    def __init__(self, value=0.0):
        self.value = value
        self.sleeps = []

    def __call__(self):
        return self.value

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += seconds


def run(chain, *, clock=None, sleep=None, executor=None, streamed=True, events=None,
        started_at=None, settings=None):
    clock = clock or FakeClock()
    event_list = events if events is not None else []

    async def emit(name, data):
        event_list.append((name, data))

    async def go():
        metrics = AgentMetrics()
        answer = await run_agent(
            settings=settings or chat_settings(),
            message="calculate something",
            history=[{"role": "user", "content": "older"},
                     {"role": "assistant", "content": "previous answer", "sources": []}],
            persona=get_persona("personal-research-analyst"),
            timezone="Asia/Manila",
            request_id="r_loop01",
            dependencies=AgentDependencies(
                chain_factory=lambda: chain,
                clock=clock,
                wall_clock=lambda: FIXED_NOW,
                sleep=sleep or clock.sleep,
                tool_executor=executor,
            ),
            started_at=started_at,
            streamed=streamed,
            emit=emit,
            metrics=metrics,
        )
        return answer, metrics

    return asyncio.run(go()), clock, event_list


def test_l1_switch_event_happens_before_groq_answer():
    chain = FakeChain([
        ProviderError("rate_limited", "gemini", "gemini-3.5-flash-lite", 429),
        result("Groq answer", provider="groq", model="openai/gpt-oss-120b"),
    ])
    (answer, metrics), _, events = run(chain)
    assert [(name, data) for name, data in events if name == "switch"] == [
        ("switch", {"from": "gemini", "to": "groq"})
    ]
    assert answer["provider"] == "groq"
    assert metrics.provider == "groq"
    assert chain.closed


def test_l4_every_provider_failure_raises_safe_unavailable():
    chain = FakeChain([
        ProviderError("server", "gemini", "gemini-3.5-flash-lite", 500),
        ProviderError("rate_limited", "groq", "openai/gpt-oss-120b", 429),
    ])
    with pytest.raises(AppError) as error:
        run(chain)
    assert error.value.status_code == 503
    assert error.value.code == "llm_unavailable"
    assert error.value.message == "The AI services are busy. Try again in a minute."
    assert chain.closed


def test_step_limit_makes_one_closing_call_and_marks_incomplete():
    replies = [result(tool_calls=[tool_call("calculate", {"expression": f"{i}+1"}, f"c{i}")])
               for i in range(8)]
    replies.append(result("Final from known information"))
    chain = FakeChain(replies)
    (answer, metrics), _, _ = run(chain)
    assert len(chain.calls) == 9
    assert chain.calls[-1][1] is None
    assert chain.calls[-1][0][-1]["content"].startswith("Stop using tools now.")
    assert answer["incomplete"] is True
    assert metrics.steps == 9


def test_tool_call_limit_keeps_one_result_for_every_tool_call():
    calls = [tool_call("calculate", {"expression": f"{i}+1"}, f"c{i}") for i in range(13)]
    chain = FakeChain([result(tool_calls=calls), result("Final after tool limit")])
    (answer, _), _, _ = run(chain)
    second_messages = chain.calls[1][0]
    assistant = next(item for item in second_messages if item.get("tool_calls"))
    results = [item for item in second_messages if item.get("role") == "tool"]
    assert len(assistant["tool_calls"]) == 13
    assert len(results) == 13
    assert {call["id"] for call in assistant["tool_calls"]} == {item["tool_call_id"] for item in results}
    assert results[-1]["content"] == "TOOL_ERROR: tool call limit reached."
    assert answer["incomplete"] is True


def test_time_limit_uses_final_reserve_and_marks_incomplete():
    clock = FakeClock(0)
    chain = FakeChain([result(tool_calls=[tool_call("calculate", {"expression": "1+1"})]),
                       result("Final before deadline")])

    class SlowFirstCall(FakeChain):
        async def call(self, *args, **kwargs):
            value = await super().call(*args, **kwargs)
            if len(self.calls) == 1:
                clock.value = 200
            return value

    chain = SlowFirstCall(chain.sequence)
    (answer, _), _, _ = run(chain, clock=clock)
    assert len(chain.calls) == 2
    assert chain.calls[-1][1] is None
    assert answer["incomplete"] is True


@pytest.mark.parametrize(("elapsed", "has_tool_schemas"), [(75.1, False), (75.0, True)])
def test_groq_tool_offer_requires_165_seconds(elapsed, has_tool_schemas):
    chain = FakeChain([result("Groq answer", provider="groq", model="openai/gpt-oss-120b")],
                      current=("groq", "openai/gpt-oss-120b"))
    (answer, _), _, _ = run(chain, clock=FakeClock(elapsed), started_at=0)
    assert len(chain.calls) == 1
    call_tools = chain.calls[0][1]
    assert bool(call_tools) is has_tool_schemas
    if has_tool_schemas:
        assert {schema["function"]["name"] for schema in call_tools} == {
            schema["function"]["name"] for schema in schemas_for()
        }
    assert answer["text"] == "Groq answer"
    assert answer["incomplete"] is (not has_tool_schemas)


def test_empty_provider_response_switches_to_groq_without_retrying_empty_text():
    chain = FakeChain([ProviderError("bad_response", "gemini", "gemini-3.5-flash-lite"),
                       result("Recovered answer", provider="groq", model="openai/gpt-oss-120b")])
    (answer, _), _, events = run(chain)
    assert answer["text"] == "Recovered answer"
    assert len(chain.calls) == 2
    assert any(name == "switch" and data == {"from": "gemini", "to": "groq"}
               for name, data in events)


def test_tool_failures_disable_after_two_consecutive_failures_and_success_resets():
    def executor(name, args):
        if args["expression"] in {"fail-one", "fail-two", "fail-three"}:
            raise RuntimeError("private executor details")
        return "success"

    replies = [
        result(tool_calls=[tool_call("calculate", {"expression": "fail-one"}, "a")]),
        result(tool_calls=[tool_call("calculate", {"expression": "2+2"}, "b")]),
        result(tool_calls=[tool_call("calculate", {"expression": "fail-two"}, "c")]),
        result(tool_calls=[tool_call("calculate", {"expression": "fail-three"}, "d")]),
        result("Final answer"),
    ]
    chain = FakeChain(replies)
    (answer, _), _, _ = run(chain, executor=executor)
    assert any(schema["function"]["name"] == "calculate" for schema in chain.calls[2][1])
    assert any(schema["function"]["name"] == "calculate" for schema in chain.calls[3][1])
    assert all(schema["function"]["name"] != "calculate" for schema in chain.calls[4][1])
    assert answer["text"] == "Final answer"


def test_bad_arguments_and_unknown_tool_do_not_disable_tools_and_missing_id_is_paired():
    malformed = tool_call("calculate", {"expression": "1+1"}, "bad-json")
    malformed.function.arguments = "not json"
    missing_id = tool_call("get_current_time", {}, "")
    replies = [
        result(tool_calls=[tool_call("unregistered", {}, "unknown"), malformed, missing_id]),
        result("All safe"),
    ]
    chain = FakeChain(replies)
    (answer, _), _, _ = run(chain)
    first_messages = chain.calls[1][0]
    assistant = next(item for item in first_messages if item.get("tool_calls"))
    results = [item for item in first_messages if item.get("role") == "tool"]
    assert len(assistant["tool_calls"]) == len(results) == 3
    assert all(call["id"] == item["tool_call_id"] for call, item in zip(assistant["tool_calls"], results))
    assert results[0]["content"] == "TOOL_ERROR: unknown tool."
    assert results[1]["content"] == "TOOL_ERROR: invalid tool arguments."
    assert answer["text"] == "All safe"


@pytest.mark.parametrize("remaining", [164.9, 165.0])
def test_groq_search_schema_165_second_boundary(remaining, monkeypatch):
    import backend.agent.loop as agent_loop
    search_schema = [{"type": "function", "function": {"name": "search_web"}}]
    monkeypatch.setattr(agent_loop, "schemas_for",
                        lambda enabled=None: search_schema if enabled and "search_web" in enabled else [])
    clock = FakeClock(240.0 - remaining)
    chain = FakeChain([result("At boundary", provider="groq", model="openai/gpt-oss-120b")],
                      current=("groq", "openai/gpt-oss-120b"))
    (answer, _), _, _ = run(chain, clock=clock, started_at=0)
    if remaining < 165:
        assert chain.calls[0][1] is None
        assert answer["incomplete"] is False
    else:
        assert chain.calls[0][1] is not None
        assert answer["incomplete"] is False


def test_groq_waits_twice_before_final_and_keeps_third_wait_for_final():
    clock = FakeClock()
    groq_model = "openai/gpt-oss-120b"
    chain = FakeChain([
        ProviderError("rate_limited", "groq", groq_model, 429, 1),
        result(tool_calls=[tool_call("calculate", {"expression": "1+1"}, "one")], provider="groq", model=groq_model),
        ProviderError("rate_limited", "groq", groq_model, 429, 1),
        result(tool_calls=[tool_call("calculate", {"expression": "2+2"}, "two")], provider="groq", model=groq_model),
        ProviderError("rate_limited", "groq", groq_model, 429, 1),
        result("Final after the third wait", provider="groq", model=groq_model),
    ], current=("groq", groq_model))
    (answer, _), clock, events = run(chain, clock=clock)
    assert clock.sleeps == [1, 1, 1]
    assert sum(name == "status" for name, _ in events) == 3
    assert answer["text"] == "Final after the third wait"


def test_groq_429_over_65_seconds_skips_wait_and_goes_to_final():
    groq_model = "openai/gpt-oss-120b"
    clock = FakeClock()
    chain = FakeChain([
        ProviderError("rate_limited", "groq", groq_model, 429, 66),
        result("Must not make an extra Groq call", provider="groq", model=groq_model),
    ], current=("groq", groq_model))
    with pytest.raises(AppError) as error:
        run(chain, clock=clock)
    assert clock.sleeps == []
    assert chain.current == ("groq", groq_model)
    assert error.value.code == "llm_unavailable"
    assert len(chain.calls) == 1


def test_plain_json_never_waits_on_tool_calls_and_waits_once_on_final():
    model = "openai/gpt-oss-120b"
    clock = FakeClock()
    chain = FakeChain([
        ProviderError("rate_limited", "groq", model, 429, 1),
        ProviderError("rate_limited", "groq", model, 429, 1),
    ], current=("groq", model))
    with pytest.raises(AppError) as error:
        run(chain, clock=clock, streamed=False)
    assert error.value.code == "llm_unavailable"
    assert len(chain.calls) == 3
    assert chain.calls[1][1] is None
    assert chain.calls[2][1] is None
    assert clock.sleeps == [1]


def test_groq_allows_two_tool_rounds_then_calls_final_without_tools():
    model = "openai/gpt-oss-120b"
    chain = FakeChain([
        result(tool_calls=[tool_call("calculate", {"expression": "1+1"}, "one")], provider="groq", model=model),
        result(tool_calls=[tool_call("get_current_time", {"timezone": "UTC"}, "two")], provider="groq", model=model),
        result("Final from Groq", provider="groq", model=model),
    ], current=("groq", model))
    (answer, _), _, _ = run(chain)
    assert len(chain.calls) == 3
    assert chain.calls[0][1] and chain.calls[1][1]
    assert chain.calls[2][1] is None
    assert chain.calls[2][0][-1]["content"].startswith("Stop using tools now.")
    assert answer["incomplete"] is False


def test_switch_to_groq_starts_its_two_tool_round_budget_at_the_switch():
    model = "openai/gpt-oss-120b"
    chain = FakeChain([
        result(tool_calls=[tool_call("calculate", {"expression": "1+1"}, "gemini-tool")]),
        ProviderError("server", "gemini", "gemini-3.5-flash-lite", 500),
        result(tool_calls=[tool_call("calculate", {"expression": "2+2"}, "groq-one")], provider="groq", model=model),
        result(tool_calls=[tool_call("get_current_time", {"timezone": "UTC"}, "groq-two")], provider="groq", model=model),
        result("Groq final", provider="groq", model=model),
    ])
    (answer, _), _, events = run(chain)
    assert [name for name, _ in events if name == "switch"] == ["switch"]
    assert [call[5][0] for call in chain.calls] == ["gemini", "gemini", "groq", "groq", "groq"]
    assert chain.calls[2][1] and chain.calls[3][1]
    assert chain.calls[4][1] is None
    assert answer["incomplete"] is False


def test_finish_reason_length_marks_answer_incomplete():
    chain = FakeChain([result("Cut off answer", finish_reason="length")])
    (answer, _), _, _ = run(chain)
    assert answer["text"] == "Cut off answer"
    assert answer["incomplete"] is True


def test_identical_tool_calls_use_cache_but_each_gets_a_result():
    executions = []

    def executor(name, arguments):
        executions.append((name, arguments))
        return "2"

    chain = FakeChain([
        result(tool_calls=[
            tool_call("calculate", {"expression": "1+1"}, "first"),
            tool_call("calculate", {"expression": "1+1"}, "second"),
        ]),
        result("Cached safely"),
    ])
    (answer, _), _, events = run(chain, executor=executor)
    sent = chain.calls[1][0]
    tool_messages = [message for message in sent if message.get("role") == "tool"]
    assert executions == [("calculate", {"expression": "1+1"})]
    assert [message["tool_call_id"] for message in tool_messages] == ["first", "second"]
    assert [message["content"] for message in tool_messages] == ["2", "2"]
    assert answer["text"] == "Cached safely"
    assert sum(name == "tool" for name, _ in events) == 4


def test_last_gemini_call_is_capped_at_25_seconds_when_groq_can_take_over():
    replies = [result(tool_calls=[tool_call("calculate", {"expression": f"{i}+1"}, f"c{i}")])
               for i in range(8)]
    replies.append(result("Final with Groq available"))
    chain = FakeChain(replies)
    (answer, _), _, _ = run(chain, settings=chat_settings(groq_api_key="made-up-groq-key"))
    assert chain.calls[-1][1] is None
    assert chain.calls[-1][3] == 25
    assert answer["incomplete"] is True


@pytest.mark.parametrize("remaining", [109.9, 110.0])
def test_gemini_search_110_second_boundary(remaining, monkeypatch):
    import backend.agent.loop as agent_loop

    search_schema = [{"type": "function", "function": {"name": "search_web"}}]
    monkeypatch.setattr(agent_loop, "schemas_for",
                        lambda enabled=None: search_schema if enabled and "search_web" in enabled else [])
    clock = FakeClock(240.0 - remaining)
    chain = FakeChain([result("Search planning response")])
    (answer, _), _, _ = run(chain, clock=clock, started_at=0)
    if remaining < 110:
        assert len(chain.calls) == 1
        assert chain.calls[0][1] is None
        assert answer["incomplete"] is False
    else:
        assert chain.calls[0][1] == search_schema
        assert answer["incomplete"] is False


@pytest.mark.parametrize("reader, tool, history_kept", [
    ("groq", "read_page", False),
    ("gemini", "read_page", False),
    ("groq", "search_web", False),
    ("gemini", "search_web", False),
    ("groq", "calculate", True),
])
def test_groq_never_gets_the_earlier_chat_after_web_text(reader, tool, history_kept):
    models = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-3.5-flash-lite"}
    arguments = {"read_page": {"url": "https://example.test/"}, "search_web": {"query": "tea", "max_results": 3},
                 "calculate": {"expression": "1+1"}}[tool]
    replies = [result(tool_calls=[tool_call(tool, arguments, "one")], provider=reader, model=models[reader])]
    if reader == "gemini":
        replies.append(ProviderError("rate_limited", "gemini", models["gemini"], 429))
    if tool != "read_page":
        # Groq gets one more call that offers tools before its final answer.
        replies.append(result(tool_calls=[tool_call("calculate", {"expression": "2+2"}, "two")],
                              provider="groq", model=models["groq"]))
        if reader == "gemini":
            replies.append(result(tool_calls=[tool_call("calculate", {"expression": "3+3"}, "three")],
                                  provider="groq", model=models["groq"]))
    replies.append(result("Final from Groq", provider="groq", model=models["groq"]))
    chain = FakeChain(replies, current=(reader, models[reader]))
    (answer, _), _, _ = run(chain, executor=lambda name, arguments: "Tool text")
    assert answer["text"] == "Final from Groq"
    assert "previous answer" in [item["content"] for item in chain.calls[0][0]]
    after = chain.calls[2 if reader == "gemini" else 1:]
    assert any(call[1] for call in after) is (tool != "read_page")
    for messages, _, question_index, *_ in after:
        contents = [item["content"] for item in messages]
        assert messages[0]["role"] == "system"
        assert ("previous answer" in contents) is history_kept
        assert ("older" in contents) is history_kept
        assert contents[question_index] == "calculate something"
        assert "Tool text" in contents
