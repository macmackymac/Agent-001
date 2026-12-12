import asyncio
import json
import logging
import time

import httpx2
import pytest

from backend.errors import AppError
from backend.agent.budget import estimate_request_tokens
from backend.llm.chain import LLMChain, ProviderError
from backend.logging_utils import PrivacyFormatter
from backend.settings import Settings
from backend.tests.test_llm_chain import completion_response, llm_settings, status_response
from backend.tests.test_llm_budget import long_case, seven_tool_schemas


def _clients(gemini_handler, groq_handler):
    return {
        "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(gemini_handler)),
        "groq": httpx2.AsyncClient(transport=httpx2.MockTransport(groq_handler)),
    }


def test_gemini_429_switch_is_immediate_and_next_call_stays_on_groq():
    calls = {"gemini": 0, "groq": 0}

    def gemini(request):
        calls["gemini"] += 1
        return status_response(request, 429)

    def groq(request):
        calls["groq"] += 1
        return status_response(request, 429) if calls["groq"] == 1 else completion_response(request)

    async def run():
        chain = LLMChain(llm_settings(), http_clients=_clients(gemini, groq))
        try:
            with pytest.raises(AppError):
                await chain.complete([{"role": "user", "content": "q"}], question_index=0)
            assert chain.current == ("groq", "openai/gpt-oss-120b")
            assert await chain.complete([{"role": "user", "content": "q"}], question_index=0)
            assert calls == {"gemini": 1, "groq": 2}
        finally:
            await chain.close()

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 403])
def test_bad_request_twice_and_forbidden_fall_back_to_groq(status):
    calls = {"gemini": 0, "groq": 0}

    def gemini(request):
        calls["gemini"] += 1
        return status_response(request, status)

    def groq(request):
        calls["groq"] += 1
        return completion_response(request)

    async def run():
        chain = LLMChain(llm_settings(), http_clients=_clients(gemini, groq))
        try:
            result = await chain.complete([{"role": "user", "content": "q"}], question_index=0)
            assert result.provider == "groq"
            assert calls == ({"gemini": 2, "groq": 1} if status == 400 else {"gemini": 1, "groq": 1})
        finally:
            await chain.close()

    asyncio.run(run())


def test_connection_error_falls_back_to_groq():
    def gemini(request):
        raise httpx2.ConnectError("fake private connection detail", request=request)

    async def run():
        chain = LLMChain(llm_settings(), http_clients=_clients(gemini, lambda r: completion_response(r)))
        try:
            assert (await chain.complete([{"role": "user", "content": "q"}], question_index=0)).provider == "groq"
        finally:
            await chain.close()

    asyncio.run(run())


def test_retry_after_missing_or_unreadable_is_none():
    assert ProviderError("rate_limited", "groq", "m", 429, None).retry_after is None


@pytest.mark.parametrize(("header", "expected"), [("1.25", 1.25), ("nonsense", None), (None, None)])
def test_retry_after_is_parsed_as_seconds_without_guessing(header, expected):
    def throttled(request):
        headers = {} if header is None else {"retry-after": header}
        return httpx2.Response(429, headers=headers, json={"error": {"message": "fake"}}, request=request)

    async def run():
        chain = LLMChain(llm_settings(groq_api_key=""), http_clients={
            "gemini": httpx2.AsyncClient(transport=httpx2.MockTransport(throttled))
        })
        try:
            with pytest.raises(ProviderError) as error:
                await chain.call([{"role": "user", "content": "q"}], None,
                                 question_index=0, timeout=1, request_id="r_retry")
            return error.value.retry_after
        finally:
            await chain.close()

    assert asyncio.run(run()) == expected


def test_too_long_for_backup_has_the_contract_message():
    long_question = "q" * 25_000

    async def run():
        chain = LLMChain(llm_settings(gemini_api_key="", groq_api_key="fake-groq-key"),
                         http_clients={"groq": httpx2.AsyncClient(
                             transport=httpx2.MockTransport(lambda r: completion_response(r)))})
        try:
            with pytest.raises(AppError) as error:
                await chain.complete([{"role": "user", "content": long_question}], question_index=0)
            assert error.value.code == "llm_unavailable"
            assert error.value.message == "This question is too long for the backup AI. Try a shorter one."
        finally:
            await chain.close()

    asyncio.run(run())


def test_gemini_429_groq_body_uses_budget_and_strips_unapproved_fields():
    messages, question_index, _ = long_case("Keep this exact current question.", japanese_pages=True)
    messages[question_index]["extra_content"] = "sensitive message field"
    messages[question_index + 1]["tool_calls"][0]["extra_content"] = "sensitive call field"
    bodies = []

    def gemini(request):
        return status_response(request, 429)

    def groq(request):
        body = json.loads(request.content)
        bodies.append(body)
        return completion_response(request)

    async def run():
        chain = LLMChain(llm_settings(), http_clients=_clients(gemini, groq))
        try:
            result = await chain.complete(messages, seven_tool_schemas(), question_index=question_index)
            assert result.provider == "groq"
            return result
        finally:
            await chain.close()

    result = asyncio.run(run())
    assert result.input_tokens <= 5800
    assert estimate_request_tokens(bodies[0]["messages"], bodies[0].get("tools")) <= 5800
    body_text = json.dumps(bodies[0], ensure_ascii=False)
    assert "sensitive message field" not in body_text
    assert "sensitive call field" not in body_text
    assert "extra_content" not in body_text
    assert messages[question_index]["extra_content"] == "sensitive message field"


def test_safe_formatter_prints_only_event_and_approved_fields():
    record = logging.LogRecord("backend.llm", logging.INFO, __file__, 10, "provider_failure", (), None)
    record.appa_fields = {"request_id": "r_abc123", "provider": "groq", "model": "fake",
                          "status": 429, "error_code": "rate_limited", "question": "private", "api_key": "secret"}
    printed = PrivacyFormatter().format(record)
    assert all(item in printed for item in ("r_abc123", "groq", "fake", "429", "rate_limited"))
    assert "private" not in printed and "secret" not in printed


def test_overall_timeout_covers_400_retry():
    count = 0

    async def slow_handler(request):
        nonlocal count
        count += 1
        await asyncio.sleep(0.035)
        return status_response(request, 400)

    async def run():
        transport = httpx2.MockTransport(slow_handler)
        clients = {"gemini": httpx2.AsyncClient(transport=transport)}
        settings = llm_settings(groq_api_key="")
        chain = LLMChain(settings, http_clients=clients)
        started = time.perf_counter()
        try:
            with pytest.raises(ProviderError) as error:
                await chain.call([{"role": "user", "content": "q"}], None,
                                 question_index=0, timeout=0.05, request_id="r_timeout")
            assert error.value.kind == "timeout"
        finally:
            await chain.close()
        assert time.perf_counter() - started < 0.09
        assert count <= 2

    asyncio.run(run())
