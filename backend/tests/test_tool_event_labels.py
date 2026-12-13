from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from types import SimpleNamespace

import pytest

from backend.agent.loop import AgentDependencies, run_agent
from backend.agent.personas import get_persona
from backend.tests.test_chat import FakeChain, chat_settings, result


NOW = dt.datetime(2026, 12, 13, 12, tzinfo=dt.timezone.utc)


def call(name: str, arguments: str, call_id: str = "tool-1"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name=name, arguments=arguments))


def invoke(tool_replies, *, executor=None):
    chain = FakeChain([*tool_replies, result("Answer complete")])
    events = []

    async def emit(name, payload):
        events.append((name, payload))

    async def go():
        await run_agent(settings=chat_settings(), message="Do the requested research.", history=[],
            persona=get_persona("personal-research-analyst"), timezone="UTC", request_id="r_labels",
            dependencies=AgentDependencies(chain_factory=lambda: chain, tool_executor=executor,
                wall_clock=lambda: NOW), emit=emit)

    asyncio.run(go())
    return events, chain


def tool_events(events):
    return [payload for event, payload in events if event == "tool"]


def test_search_and_page_running_and_done_events_use_argument_labels():
    replies = [
        result(tool_calls=[call("search_web", json.dumps({"query": "solar storage"}), "search-1")]),
        result(tool_calls=[call("read_page", json.dumps({"url": "https://example.com/a?secret=1"}), "page-1")]),
    ]
    events, _ = invoke(replies, executor=lambda name, args: "tool completed")
    states = {(event["id"], event["state"]): event["label"] for event in tool_events(events)}
    assert states == {
        ("search-1", "running"): "Searching: solar storage",
        ("search-1", "done"): "Searching: solar storage",
        ("page-1", "running"): "Reading example.com",
        ("page-1", "done"): "Reading example.com",
    }


def test_failed_page_keeps_same_host_only_label():
    events, _ = invoke([result(tool_calls=[call("read_page", json.dumps(
        {"url": "https://example.com/private/path?secret=value"}), "page-fail")])],
        executor=lambda name, args: (_ for _ in ()).throw(RuntimeError("private failure")))
    events_for_page = [event for event in tool_events(events) if event["id"] == "page-fail"]
    assert [(event["state"], event["label"]) for event in events_for_page] == [
        ("running", "Reading example.com"), ("failed", "Reading example.com")]


def test_long_search_query_label_is_one_line_and_capped_at_100_characters():
    query = "solar " * 50
    events, _ = invoke([result(tool_calls=[call("search_web", json.dumps({"query": query}), "long")])],
                       executor=lambda name, args: "completed")
    labels = [event["label"] for event in tool_events(events)]
    assert labels == ["Searching: " + " ".join(query.split())[:89]] * 2
    assert all(len(label) <= 100 and "\n" not in label for label in labels)


@pytest.mark.parametrize(("name", "arguments", "fixed"), [
    ("search_web", '{"query":"  "}', "Searching the web"),
    ("read_page", '{"url":"not a URL"}', "Reading page"),
    ("search_web", "not json", "Searching the web"),
])
def test_invalid_tool_arguments_keep_fixed_labels(name, arguments, fixed):
    events, _ = invoke([result(tool_calls=[call(name, arguments, "invalid")])],
                       executor=lambda name, args: "should not execute")
    assert [event["label"] for event in tool_events(events)] == [fixed, fixed]


def test_cache_hit_reuses_search_label_and_search_words_are_not_logged(caplog):
    query = "private query phrase"
    replies = [
        result(tool_calls=[call("search_web", json.dumps({"query": query}), "first")]),
        result(tool_calls=[call("search_web", json.dumps({"query": query}), "second")]),
    ]

    def fail_search(name, args):
        raise RuntimeError("private network detail")

    with caplog.at_level(logging.WARNING):
        events, _ = invoke(replies, executor=fail_search)
    emitted = [event for event in tool_events(events) if event["id"] in {"first", "second"}]
    assert [(event["id"], event["state"], event["label"]) for event in emitted] == [
        ("first", "running", "Searching: private query phrase"),
        ("first", "failed", "Searching: private query phrase"),
        ("second", "running", "Searching: private query phrase"),
        ("second", "failed", "Searching: private query phrase"),
    ]
    assert query not in caplog.text
