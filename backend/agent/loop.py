from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from backend.agent.personas import Persona
from backend.agent.prompts import build_system_prompt
from backend.errors import AppError
from backend.llm.base import tool_call_payload
from backend.llm.chain import LLMChain, LLMResult, ProviderError
from backend.logging_utils import log_event, log_exception
from backend.settings import Settings
from backend.tools.registry import TOOL_NAMES, execute_tool, schemas_for

STEP_LIMIT = 8
TOOL_CALL_LIMIT = 12
TOOL_FAILURE_LIMIT = 2
MAX_TOOL_SECONDS = 20
QUESTION_LIMIT_STREAM = 240.0
QUESTION_LIMIT_JSON = 100.0
FINAL_RESERVE_SECONDS = 45.0
GROQ_MAX_WAIT_SECONDS = 65.0
ANSWER_MAX_CHARS = 60_000
CLOSING_INSTRUCTION = (
    "Stop using tools now. Answer with the information you already have, "
    "and state plainly what you could not find out."
)


@dataclass(frozen=True, slots=True)
class AgentDependencies:
    chain_factory: Callable[[], LLMChain]
    clock: Callable[[], float] = time.monotonic
    wall_clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc)
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    tool_executor: Callable[[str, dict[str, Any]], Any] | None = None


@dataclass(slots=True)
class AgentMetrics:
    provider: str | None = None
    model: str | None = None
    tool_names: list[str] | None = None
    steps: int = 0


class _GoFinal(Exception):
    def __init__(self, *, incomplete: bool = False) -> None:
        self.incomplete = incomplete


class _ProviderSwitched(Exception):
    pass


async def run_agent(
    *,
    settings: Settings,
    message: str,
    history: list[dict[str, Any]],
    persona: Persona,
    timezone: str,
    request_id: str,
    dependencies: AgentDependencies,
    started_at: float | None = None,
    streamed: bool = True,
    emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    metrics: AgentMetrics | None = None,
) -> dict[str, Any]:
    """Run one stateless chat question and return the API answer data."""
    if not settings.gemini_api_key and not settings.groq_api_key:
        raise AppError(503, "not_configured", "No AI service is configured.")
    emit = emit or _no_event
    metrics = metrics or AgentMetrics()
    metrics.tool_names = []
    clock = dependencies.clock
    now_clock = clock()
    request_started = started_at if started_at is not None else now_clock
    # The request-start mark comes from middleware; fake clocks start at that same point.
    duration = QUESTION_LIMIT_STREAM if streamed else QUESTION_LIMIT_JSON
    deadline = request_started + duration
    system = build_system_prompt(
        persona,
        now=dependencies.wall_clock(),
        timezone=timezone,
        google_connected=False,
    )
    messages = [{"role": "system", "content": system}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})
    question_index = len(messages) - 1

    chain = dependencies.chain_factory()
    waits = 0
    steps = 0
    total_tool_calls = 0
    groq_tool_rounds = 0
    failures: dict[str, int] = {}
    disabled: set[str] = set()
    cache: dict[str, tuple[str, bool]] = {}
    tool_names: list[str] = []
    incomplete = False
    successful_search = False

    def update_metrics() -> None:
        metrics.provider, metrics.model = chain.current or (None, None)
        metrics.tool_names = tool_names[:]
        metrics.steps = steps

    def remaining() -> float:
        return max(0.0, deadline - clock())

    async def safe_emit(name: str, data: dict[str, Any]) -> None:
        await emit(name, data)

    def result_message(result: LLMResult) -> Any:
        completion = result.completion
        choices = _get(completion, "choices", []) or []
        return _get(choices[0], "message") if choices else None

    def safe_text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", "replace").decode("utf-8")

    def clean_result(value: str) -> tuple[str, bool]:
        value = safe_text(value)
        if len(value) > ANSWER_MAX_CHARS:
            return value[:ANSWER_MAX_CHARS], True
        return value, False

    async def record_failure(error: ProviderError) -> tuple[str, str] | None:
        log_exception(
            logging.getLogger("backend.agent.loop"),
            error,
            request_id=request_id,
            event="provider_exception",
            level=logging.WARNING,
            provider=error.provider,
            model=error.model,
            status=error.status,
            error_code=error.kind,
        )
        switch = chain.fail_over()
        if switch is not None:
            target = chain.current
            log_event(
                logging.getLogger("backend.agent.loop"),
                "provider_switch",
                request_id=request_id,
                provider=switch[1],
                model=target[1] if target else None,
                status=error.status,
                error_code=error.kind,
            )
            await safe_emit("switch", {"from": switch[0], "to": switch[1]})
        return switch

    def timeout_for_call(*, final: bool) -> float:
        left = remaining()
        if final:
            timeout = min(60.0, left)
            if chain.current and chain.current[0] == "gemini" and settings.groq_api_key:
                timeout = min(timeout, 25.0)
            return timeout
        available = max(0.0, left - FINAL_RESERVE_SECONDS)
        timeout = min(60.0, available)
        if chain.current and chain.current[0] == "gemini" and settings.groq_api_key and left <= 105:
            timeout = min(timeout, 25.0)
        return timeout

    async def maybe_wait(error: ProviderError, *, final: bool, offers_tools: bool) -> bool:
        nonlocal waits
        retry_after = error.retry_after
        if retry_after is None or retry_after > GROQ_MAX_WAIT_SECONDS:
            return False
        left = remaining()
        if not streamed:
            if not final or waits >= 1 or left - retry_after < 10:
                return False
        elif final:
            if waits >= 3 or left - retry_after < 10:
                return False
        else:
            if waits >= 2:
                return False
            required_after_wait = 165.0 if offers_tools else FINAL_RESERVE_SECONDS
            if left - retry_after < required_after_wait:
                return False
        waits += 1
        await safe_emit(
            "status",
            {"text": "Waiting for the backup AI"},
        )
        await dependencies.sleep(retry_after)
        return True

    async def call_provider(call_messages: list[dict[str, Any]], *, final: bool,
                            call_tools: list[dict[str, Any]] | None) -> LLMResult:
        nonlocal steps, incomplete
        while True:
            current = chain.current
            if current is None:
                raise AppError(503, "not_configured", "No AI service is configured.")
            offers_tools = bool(call_tools)
            offered_names = {
                item.get("function", {}).get("name")
                for item in (call_tools or [])
                if isinstance(item, dict) and isinstance(item.get("function"), dict)
            }
            if streamed and offers_tools and not final:
                minimum = 165 if current[0] == "groq" else 110 if "search_web" in offered_names else None
                if minimum is not None and remaining() < minimum:
                    incomplete = True
                    raise _GoFinal(incomplete=True)
            timeout = timeout_for_call(final=final)
            if timeout <= 0:
                if not final:
                    incomplete = True
                    raise _GoFinal(incomplete=True)
                raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.")
            steps += 1
            update_metrics()
            try:
                result = await chain.call(
                    call_messages,
                    call_tools,
                    question_index=question_index,
                    timeout=timeout,
                    request_id=request_id,
                )
                metrics.provider, metrics.model = result.provider, result.model
                metrics.steps = steps
                return result
            except ProviderError as error:
                current_name = chain.current[0] if chain.current else error.provider
                if current_name == "groq" and error.kind == "rate_limited":
                    if await maybe_wait(error, final=final, offers_tools=offers_tools):
                        continue
                    if offers_tools and not final:
                        raise _GoFinal(incomplete=remaining() < 165)
                switch = await record_failure(error)
                if switch is None:
                    if error.kind == "too_long":
                        raise AppError(503, "llm_unavailable", "This question is too long for the backup AI. Try a shorter one.") from None
                    raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.") from None
                raise _ProviderSwitched()

    async def final_answer(*, mark_incomplete: bool) -> dict[str, Any]:
        nonlocal incomplete
        incomplete = incomplete or mark_incomplete
        call_messages = messages + [{"role": "user", "content": CLOSING_INSTRUCTION}]
        empty_retried = False
        while True:
            try:
                result = await call_provider(call_messages, final=True, call_tools=None)
            except _ProviderSwitched:
                continue
            response_message = result_message(result)
            text = safe_text(_get(response_message, "content"))
            # A final call's tool calls are deliberately ignored.
            finish_reason = result.finish_reason
            if finish_reason == "length":
                incomplete = True
            if text:
                text, cut = clean_result(text)
                incomplete = incomplete or cut
                update_metrics()
                return {
                    "text": text,
                    "sources": [],
                    "provider": result.provider,
                    "model": result.model,
                    "used_google": False,
                    "incomplete": incomplete,
                }
            if empty_retried:
                raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.")
            empty_retried = True

    try:
        answer: dict[str, Any] | None = None
        force_final = False
        empty_retry_needed = False
        while answer is None:
            if force_final or steps >= STEP_LIMIT or total_tool_calls >= TOOL_CALL_LIMIT or remaining() <= FINAL_RESERVE_SECONDS:
                answer = await final_answer(mark_incomplete=True)
                break

            current = chain.current
            if current is None:
                raise AppError(503, "not_configured", "No AI service is configured.")
            available_tools = schemas_for(set(TOOL_NAMES) - disabled)
            if current[0] == "groq" and groq_tool_rounds >= 2:
                answer = await final_answer(mark_incomplete=False)
                break

            try:
                result = await call_provider(messages, final=False, call_tools=available_tools or None)
            except _GoFinal as signal:
                incomplete = incomplete or signal.incomplete
                force_final = True
                continue
            except _ProviderSwitched:
                continue

            response_message = result_message(result)
            if response_message is None:
                raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.")
            text = safe_text(_get(response_message, "content"))
            raw_calls = _get(response_message, "tool_calls", []) or []

            if result.finish_reason == "length":
                incomplete = True
                if text:
                    text, cut = clean_result(text)
                    answer = {"text": text, "sources": [], "provider": result.provider,
                              "model": result.model, "used_google": False, "incomplete": True}
                    break

            if not raw_calls:
                if text:
                    text, cut = clean_result(text)
                    incomplete = incomplete or cut
                    answer = {"text": text, "sources": [], "provider": result.provider,
                              "model": result.model, "used_google": False, "incomplete": incomplete}
                    break
                if empty_retry_needed:
                    raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.")
                empty_retry_needed = True
                force_final = True
                continue

            if current[0] == "groq":
                groq_tool_rounds += 1
            assistant_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for raw_call in raw_calls:
                payload = tool_call_payload(raw_call)
                call_id = payload.get("id")
                if not isinstance(call_id, str) or not call_id:
                    call_id = "t_" + secrets.token_hex(6)
                    payload["id"] = call_id
                function = payload.get("function") or {}
                tool_name = function.get("name") if isinstance(function, dict) else ""
                name = tool_name if tool_name in TOOL_NAMES else "unknown"
                arguments_text = function.get("arguments", "") if isinstance(function, dict) else ""
                if not isinstance(arguments_text, str):
                    arguments_text = safe_text(arguments_text)
                try:
                    parsed_args = json.loads(arguments_text)
                    cache_key = name + ":" + json.dumps(parsed_args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed_args = None
                    cache_key = ""
                await safe_emit("tool", {"id": call_id, "name": name, "state": "running",
                                          "label": "Calculating" if name == "calculate" else "Getting current time" if name == "get_current_time" else "Using tool"})
                if cache_key and cache_key in cache:
                    tool_content, outcome_failed = cache[cache_key]
                    counts_as_failure = False
                    await safe_emit("tool", {"id": call_id, "name": name,
                                              "state": "failed" if outcome_failed else "done",
                                              "label": "Calculating" if name == "calculate" else "Getting current time" if name == "get_current_time" else "Using tool"})
                elif total_tool_calls >= TOOL_CALL_LIMIT:
                    tool_content = "TOOL_ERROR: tool call limit reached."
                    outcome_failed = False
                    counts_as_failure = False
                    incomplete = True
                    force_final = True
                    await safe_emit("tool", {"id": call_id, "name": name, "state": "failed",
                                              "label": "Tool call limit reached"})
                else:
                    total_tool_calls += 1
                    if name in disabled:
                        from backend.tools.basic import ToolOutcome
                        outcome = ToolOutcome("TOOL_ERROR: this tool is temporarily disabled.", failed=True,
                                              counts_as_failure=False, label="Tool disabled")
                    else:
                        try:
                            now_dt = dependencies.wall_clock()
                            outcome = await execute_tool(
                                tool_name,
                                arguments_text,
                                default_timezone=timezone,
                                now=now_dt,
                                executor=dependencies.tool_executor,
                            )
                        except Exception as exc:
                            log_exception(logging.getLogger("backend.agent.loop"), exc,
                                          request_id=request_id, event="exception",
                                          level=logging.WARNING, error_code="tool_failure")
                            from backend.tools.basic import ToolOutcome
                            outcome = ToolOutcome("TOOL_ERROR: tool failed.", failed=True,
                                                  counts_as_failure=True, label="Tool failed")
                    tool_content = safe_text(outcome.content)
                    outcome_failed = outcome.failed
                    counts_as_failure = outcome.counts_as_failure
                    if name in TOOL_NAMES and name not in tool_names:
                        tool_names.append(name)
                    if counts_as_failure:
                        failures[name] = failures.get(name, 0) + 1
                        if failures[name] >= TOOL_FAILURE_LIMIT:
                            disabled.add(name)
                    elif not outcome_failed:
                        failures[name] = 0
                    if cache_key:
                        cache[cache_key] = (tool_content, outcome_failed)
                    await safe_emit("tool", {"id": call_id, "name": name,
                                              "state": "failed" if outcome_failed else "done",
                                              "label": outcome.label or "Using tool"})
                assistant_calls.append(payload)
                tool_results.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})
            messages.append({"role": "assistant", "content": None, "tool_calls": assistant_calls})
            messages.extend(tool_results)
            update_metrics()
        update_metrics()
        return answer
    finally:
        await chain.close()


async def _no_event(name: str, data: dict[str, Any]) -> None:
    return None


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)
