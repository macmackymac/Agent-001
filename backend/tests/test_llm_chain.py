import asyncio
import copy
import json
import logging

import httpx2
import pytest

from backend.agent.budget import (
    QuestionTooLong,
    estimate_request_tokens,
    estimate_tokens,
    fit_request,
)
from backend.errors import AppError
from backend.llm.base import tool_call_payload
from backend.llm.chain import GROQ_COMPLETION_RESERVE, LLMChain
from backend.logging_utils import (
    configure_logging,
    log_event,
    log_exception,
)
from backend.settings import Settings


def llm_settings(**changes):
    values = {
        "app_env": "development",
        "app_base_url": "https://appa.example.test",
        "app_password": "made-up-test-password",
        "session_secret": "made-up-test-session-secret-long-enough",
        "gemini_api_key": "made-up-gemini-key-for-tests",
        "groq_api_key": "made-up-groq-key-for-tests",
    }
    values.update(changes)
    return Settings(**values)


def completion_response(request, *, content="fake answer", tool_calls=None):
    model = json.loads(request.content)["model"]
    message = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls is not None:
        message["content"] = None
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    payload = {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
        },
    }
    return httpx2.Response(200, json=payload, request=request)


def status_response(request, status):
    return httpx2.Response(
        status,
        json={
            "error": {
                "message": "fake provider private response text",
                "type": "fake_error",
                "code": "private_fake_code",
            }
        },
        request=request,
    )


def run_chain(
    settings,
    gemini_handler=None,
    groq_handler=None,
    messages=None,
    tools=None,
    *,
    request_id="r_abc123",
    logger=None,
):
    async def run():
        http_clients = {}
        if settings.gemini_api_key:
            http_clients["gemini"] = httpx2.AsyncClient(
                transport=httpx2.MockTransport(
                    gemini_handler
                    or (lambda request: completion_response(request))
                )
            )
        if settings.groq_api_key:
            http_clients["groq"] = httpx2.AsyncClient(
                transport=httpx2.MockTransport(
                    groq_handler
                    or (lambda request: completion_response(request))
                )
            )
        chain = LLMChain(settings, http_clients=http_clients, logger=logger)
        try:
            return await chain.complete(
                messages or [{"role": "user", "content": "test question"}],
                tools,
                question_index=len(messages or [{"role": "user", "content": "test question"}]) - 1,
                request_id=request_id,
            )
        finally:
            await chain.close()

    return asyncio.run(run())


@pytest.mark.parametrize("failure", [429, 500, 401, 404, "timeout"])
def test_l1_gemini_failures_fall_back_to_groq_with_switch(failure):
    calls = {"gemini": 0, "groq": 0}
    groq_requests = []

    def gemini_handler(request):
        calls["gemini"] += 1
        if failure == "timeout":
            raise httpx2.ReadTimeout("fake private timeout", request=request)
        return status_response(request, failure)

    def groq_handler(request):
        calls["groq"] += 1
        groq_requests.append(json.loads(request.content))
        return completion_response(request, content="groq fake answer")

    result = run_chain(
        llm_settings(),
        gemini_handler,
        groq_handler,
        [
            {"role": "system", "content": "fixed rules"},
            {"role": "user", "content": "question"},
        ],
    )
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert result.switches == (("gemini", "groq"),)
    assert calls == {"gemini": 1, "groq": 1}
    assert groq_requests[0]["reasoning_effort"] == "low"
    assert groq_requests[0]["max_completion_tokens"] == 1200


def test_l2_gemini_signature_is_preserved_for_gemini_and_removed_for_groq():
    signature = {"google": {"thought_signature": "made-up-signature"}}
    gemini_requests = []
    groq_requests = []

    def gemini_handler(request):
        body = json.loads(request.content)
        gemini_requests.append(body)
        if len(gemini_requests) == 2:
            return status_response(request, 429)
        return completion_response(
            request,
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": "{\"expression\":\"1+1\"}",
                    },
                    "extra_content": signature,
                }
            ],
        )

    def groq_handler(request):
        groq_requests.append(json.loads(request.content))
        return completion_response(request, content="backup answer")

    async def run():
        http_clients = {
            "gemini": httpx2.AsyncClient(
                transport=httpx2.MockTransport(gemini_handler)
            ),
            "groq": httpx2.AsyncClient(
                transport=httpx2.MockTransport(groq_handler)
            ),
        }
        chain = LLMChain(llm_settings(), http_clients=http_clients)
        try:
            first = await chain.complete(
                [
                    {"role": "system", "content": "fixed rules"},
                    {"role": "user", "content": "calculate"},
                ], question_index=1,
            )
            tool_call = first.completion.choices[0].message.tool_calls[0]
            payload = tool_call_payload(tool_call)
            assert payload["extra_content"] == signature
            messages = [
                {"role": "system", "content": "fixed rules"},
                {"role": "user", "content": "calculate"},
                {"role": "assistant", "content": None, "tool_calls": [payload]},
                {"role": "tool", "tool_call_id": "call_1", "content": "2"},
                {"role": "user", "content": "explain the result"},
            ]
            original = copy.deepcopy(messages)
            second = await chain.complete(messages, question_index=4)
            assert second.provider == "groq"
            assert second.switches == (("gemini", "groq"),)
            third = await chain.complete(messages, question_index=4)
            assert third.provider == "groq"
            assert third.switches == ()
            return messages, original
        finally:
            await chain.close()

    messages, original = asyncio.run(run())
    assert len(gemini_requests) == 2
    assert len(groq_requests) == 2
    assert gemini_requests[1]["messages"][2]["tool_calls"][0][
        "extra_content"
    ] == signature
    groq_tool_call = groq_requests[0]["messages"][2]["tool_calls"][0]
    assert "extra_content" not in groq_tool_call
    assert messages == original


@pytest.mark.parametrize("status", [400, 413])
def test_llm_request_size_error_retries_same_provider_once_with_trimmed_history(status):
    requests = []

    def gemini_handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return status_response(request, status)
        return completion_response(request, content="retried successfully")

    original = [
        {"role": "system", "content": "fixed rules must remain"},
        {"role": "user", "content": "old history " + "h" * 200},
        {"role": "assistant", "content": "old answer " + "a" * 200},
        {"role": "user", "content": "new question must remain"},
    ]
    result = run_chain(
        llm_settings(groq_api_key=""),
        gemini_handler=gemini_handler,
        messages=original,
    )
    assert result.provider == "gemini"
    assert len(requests) == 2
    assert requests[0]["messages"][0] == requests[1]["messages"][0]
    assert requests[0]["messages"][-1] == requests[1]["messages"][-1]
    assert len(requests[1]["messages"]) == 2
    assert requests[1]["messages"][-1] == original[-1]
    assert original[1]["content"] == "old history " + "h" * 200

def _tool_schemas():
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}",
                "description": "A made-up test schema for safe token accounting.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                },
            },
        }
        for index in range(6)
    ]


def _long_context(japanese=False):
    system = (
        "LONGEST PERSONA AND FIXED RULES: preserve these system instructions.\n"
        + "Persona details. " * 680
        + "\nRULES THAT ALWAYS APPLY: never remove this text."
    )
    messages = [{"role": "system", "content": system}]
    for index in range(20):
        messages.extend(
            [
                {"role": "user", "content": f"Old question {index}: " + "h" * 700},
                {"role": "assistant", "content": f"Old answer {index}: " + "a" * 700},
            ]
        )
    page = (
        "日本語の参考ページ本文。追加情報です。"
        if japanese
        else "Long English reference page content. "
    )
    for index in range(3):
        call_id = f"read_{index}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_page",
                            "arguments": "{\"url\":\"https://example.test/\"}",
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": (page * (700 if japanese else 400))[:12_000],
            }
        )
    messages.append(
        {
            "role": "user",
            "content": "CURRENT QUESTION: keep this current question intact.",
        }
    )
    return messages, system


@pytest.mark.parametrize(
    "japanese",
    [False, True],
    ids=["english-pages", "japanese-pages"],
)
def test_l3_groq_budget_keeps_system_rules_question_and_tool_pairs(japanese):
    messages, system = _long_context(japanese)
    tools = _tool_schemas()
    initial_tokens = estimate_request_tokens(messages, tools)
    result = fit_request(
        messages,
        tools,
        len(messages) - 1,
        max_request_tokens=7000,
        reserve=GROQ_COMPLETION_RESERVE,
    )
    assert result.total_tokens <= 7000
    assert result.total_tokens == result.input_tokens + 1200
    assert result.messages[0]["content"] == system
    assert result.messages[-1]["content"].startswith("CURRENT QUESTION:")
    assert len(result.messages) <= len(messages)
    assert result.input_tokens == estimate_request_tokens(result.messages, result.tools)
    assert estimate_tokens(system) >= 3000
    assert all(m.get("content") != "" for m in result.messages)
    for index, message in enumerate(result.messages):
        if message.get("tool_calls"):
            paired_results = [
                candidate
                for candidate in result.messages[index + 1 : index + 2]
                if candidate.get("role") == "tool"
            ]
            assert paired_results
            assert paired_results[0]["tool_call_id"] == message["tool_calls"][0]["id"]
    assert initial_tokens > result.total_tokens


def test_l3_request_estimator_counts_japanese_as_one_token_per_character():
    japanese = "東京の研究結果"
    ascii_text = "a" * len(japanese)
    assert estimate_tokens(japanese) == len(japanese)
    assert estimate_tokens(ascii_text) == 2


def test_provider_clients_use_httpx2_zero_retries_and_expected_endpoints():
    settings = llm_settings()
    async def inspect_clients():
        clients = {
            "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: completion_response(request))),
            "groq": httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: completion_response(request))),
        }
        chain = LLMChain(settings, http_clients=clients)
        try:
            gemini, groq = chain.providers
            assert gemini.client.max_retries == 0
            assert groq.client.max_retries == 0
            assert isinstance(gemini.client._client, httpx2.AsyncClient)
            assert isinstance(groq.client._client, httpx2.AsyncClient)
            assert str(gemini.client.base_url) == "https://generativelanguage.googleapis.com/v1beta/openai/"
            assert str(groq.client.base_url) == "https://api.groq.com/openai/v1/"
        finally:
            await chain.close()

    asyncio.run(inspect_clients())

def test_l4_no_keys_returns_not_configured():
    chain_settings = llm_settings(gemini_api_key="", groq_api_key="")
    with pytest.raises(AppError) as error:
        run_chain(chain_settings)
    assert error.value.status_code == 503
    assert error.value.code == "not_configured"


def test_l4_all_providers_failing_returns_safe_llm_unavailable():
    import io
    from backend.logging_utils import PrivacyFormatter

    def fail(request):
        return status_response(request, 500)

    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(PrivacyFormatter())
    logger = logging.getLogger("backend.llm.chain")
    logger.addHandler(handler)
    try:
        with pytest.raises(AppError) as error:
            run_chain(
                llm_settings(), fail, fail, request_id="r_saf123", logger=logger
            )
    finally:
        logger.removeHandler(handler)
    assert error.value.status_code == 503
    assert error.value.code == "llm_unavailable"
    assert error.value.message == "The AI services are busy. Try again in a minute."
    printed = output.getvalue()
    assert "r_saf123" in printed
    assert "gemini" in printed and "groq" in printed
    assert "500" in printed and "server" in printed
    assert "made-up-gemini-key-for-tests" not in printed
    assert "made-up-groq-key-for-tests" not in printed
    assert "fake provider private response text" not in printed


def test_logging_whitelist_redacts_exceptions_and_quiets_client_libraries(caplog):
    logger = logging.getLogger("backend.test.privacy")
    try:
        raise RuntimeError("secret message and answer must never be logged")
    except RuntimeError as exc:
        log_exception(
            logger,
            exc,
            request_id="r_priv01",
            provider="gemini",
            model="made-up-model",
        )

    record = caplog.records[-1]
    fields = record.__dict__["appa_fields"]
    assert fields["request_id"] == "r_priv01"
    assert fields["exception_class"] == "RuntimeError"
    assert fields["file"] == "test_llm_chain.py"
    assert fields["line"] > 0
    assert "secret message" not in caplog.text
    assert "secret message" not in repr(fields)
    assert set(fields) <= {
        "request_id",
        "provider",
        "model",
        "exception_class",
        "file",
        "line",
    }

    with pytest.raises(ValueError):
        log_event(logger, "provider_failure", message="must reject arbitrary content")

    for name in ("openai", "httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.INFO)
    configure_logging()
    for name in ("openai", "httpx", "httpx2"):
        assert logging.getLogger(name).level >= logging.WARNING


def test_budget_fails_if_system_prompt_and_question_alone_exceed_limit():
    messages = [
        {"role": "system", "content": "S" * 30_000},
        {"role": "user", "content": "Q" * 30_000},
    ]
    with pytest.raises(QuestionTooLong):
        fit_request(
            messages,
            None,
            1,
            max_request_tokens=7000,
            reserve=GROQ_COMPLETION_RESERVE,
        )
