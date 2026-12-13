from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import httpx2
import openai

from backend.agent.budget import QuestionTooLong, fit_request, halve_context_for_retry
from backend.errors import AppError
from backend.llm.base import ChatProvider
from backend.llm.gemini import create_gemini_provider
from backend.llm.groq import create_groq_provider
from backend.logging_utils import log_event, log_exception
from backend.settings import Settings

GROQ_COMPLETION_RESERVE = 1200
GEMINI_INPUT_LIMIT = 60_000
BACKUP_TOO_LONG_MESSAGE = "This question is too long for the backup AI. Try a shorter one."


@dataclass(slots=True)
class ProviderError(Exception):
    kind: str
    provider: str
    model: str
    status: int | None = None
    retry_after: float | None = None


@dataclass(slots=True)
class LLMResult:
    provider: str
    model: str
    completion: Any
    switches: tuple[tuple[str, str], ...]
    tools_omitted: bool = False
    input_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = None


class LLMChain:
    """One provider chain instance belongs to one question."""

    def __init__(self, settings: Settings, providers: list[ChatProvider] | None = None,
                 *, http_clients: dict[str, httpx2.AsyncClient] | None = None,
                 logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger("backend.llm.chain")
        self.providers = providers if providers is not None else self._build_providers(http_clients or {})
        self.active_index = 0

    @property
    def current(self) -> tuple[str, str] | None:
        if not self.providers:
            return None
        provider = self.providers[min(self.active_index, len(self.providers) - 1)]
        return provider.name, provider.model

    def _build_providers(self, clients: dict[str, httpx2.AsyncClient]) -> list[ChatProvider]:
        providers = []
        if self.settings.gemini_api_key:
            providers.append(create_gemini_provider(self.settings, http_client=clients.get("gemini")))
        if self.settings.groq_api_key:
            providers.append(create_groq_provider(self.settings, http_client=clients.get("groq")))
        return providers

    async def close(self) -> None:
        for provider in self.providers:
            await provider.close()

    def fail_over(self) -> tuple[str, str] | None:
        if self.active_index + 1 >= len(self.providers):
            return None
        previous = self.providers[self.active_index].name
        self.active_index += 1
        provider = self.providers[self.active_index]
        return previous, provider.name

    async def call(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                   *, question_index: int, timeout: float, request_id: str) -> LLMResult:
        if not self.providers:
            raise AppError(503, "not_configured", "No AI service is configured.")
        provider = self.providers[min(self.active_index, len(self.providers) - 1)]
        try:
            prepared = self._prepare(provider, messages, tools, question_index)
        except QuestionTooLong as exc:
            raise ProviderError("too_long", provider.name, provider.model) from exc
        sent_messages, sent_tools, omitted, input_tokens, total_tokens, sent_question_index = prepared
        try:
            async with asyncio.timeout(timeout):
                try:
                    completion = await self._network_call(provider, sent_messages, sent_tools)
                except ProviderError as error:
                    if error.kind != "bad_request" or error.status not in {400, 413}:
                        raise
                    reduced, retry_question_index = halve_context_for_retry(sent_messages, sent_question_index)
                    try:
                        retry_prepared = self._prepare(provider, reduced, sent_tools, retry_question_index,
                                                       tools_omitted=omitted)
                    except QuestionTooLong:
                        raise ProviderError("too_long", provider.name, provider.model,
                                            error.status) from None
                    sent_messages, sent_tools, omitted, input_tokens, total_tokens, sent_question_index = retry_prepared
                    completion = await self._network_call(provider, sent_messages, sent_tools)
        except TimeoutError:
            raise ProviderError("timeout", provider.name, provider.model) from None
        choices = getattr(completion, "choices", None)
        if not choices or not getattr(choices[0], "message", None):
            raise ProviderError("bad_response", provider.name, provider.model)
        response_message = choices[0].message
        response_content = getattr(response_message, "content", None)
        response_calls = getattr(response_message, "tool_calls", None) or []
        if not response_calls and (not isinstance(response_content, str) or not response_content.strip()):
            raise ProviderError("bad_response", provider.name, provider.model)
        finish_reason = getattr(choices[0], "finish_reason", None)
        return LLMResult(provider.name, provider.model, completion, (), omitted,
                         input_tokens, total_tokens, finish_reason)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                       *, question_index: int | None = None, timeout: float = 60.0,
                       request_id: str = "r_unknown") -> LLMResult:
        if not self.providers:
            raise AppError(503, "not_configured", "No AI service is configured.")
        if question_index is None:
            raise ValueError("question_index must identify the original question.")
        switches = []
        while self.current is not None:
            provider = self.providers[self.active_index]
            try:
                result = await self.call(messages, tools, question_index=question_index,
                                         timeout=timeout, request_id=request_id)
                result.switches = tuple(switches)
                return result
            except ProviderError as exc:
                log_exception(self.logger, exc, request_id=request_id, event="provider_exception",
                               level=logging.WARNING, provider=exc.provider, model=exc.model,
                               status=exc.status, error_code=exc.kind)
                switch = self.fail_over()
                if switch is None:
                    if exc.kind == "too_long":
                        raise AppError(503, "llm_unavailable", BACKUP_TOO_LONG_MESSAGE) from None
                    raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.") from None
                _, next_provider_name = switch
                next_provider = self.providers[self.active_index]
                switches.append(switch)
                log_event(self.logger, "provider_switch", request_id=request_id,
                          provider=next_provider.name, model=next_provider.model,
                          status=exc.status, error_code=exc.kind)
        raise AppError(503, "llm_unavailable", "The AI services are busy. Try again in a minute.")

    async def _network_call(self, provider: ChatProvider, messages: list[dict[str, Any]],
                            tools: list[dict[str, Any]] | None):
        try:
            if provider.name == "groq":
                completion = await provider.complete(messages, tools, reasoning_effort="low",
                                                      max_completion_tokens=GROQ_COMPLETION_RESERVE)
            else:
                completion = await provider.complete(messages, tools)
        except openai.APIStatusError as exc:
            status = exc.status_code
            kind = "rate_limited" if status == 429 else "auth" if status in {401, 403} else "model_gone" if status == 404 else "bad_request" if status in {400, 413} else "server" if status >= 500 else "bad_response"
            header = exc.response.headers.get("retry-after")
            try:
                retry_after = float(header) if header is not None else None
                if retry_after is not None and (retry_after < 0 or not math.isfinite(retry_after)):
                    retry_after = None
            except (TypeError, ValueError):
                retry_after = None
            raise ProviderError(kind, provider.name, provider.model, status, retry_after) from None
        except openai.APITimeoutError:
            raise ProviderError("timeout", provider.name, provider.model) from None
        except openai.OpenAIError as exc:
            status = getattr(exc, "status_code", None)
            kind = "connection" if isinstance(exc, openai.APIConnectionError) else "bad_response"
            raise ProviderError(kind, provider.name, provider.model, status) from None
        except TimeoutError:
            raise ProviderError("timeout", provider.name, provider.model) from None
        except json.JSONDecodeError:
            raise ProviderError("bad_response", provider.name, provider.model) from None
        return completion

    def _prepare(self, provider: ChatProvider, messages: list[dict[str, Any]],
                 tools: list[dict[str, Any]] | None, question_index: int,
                 *, tools_omitted: bool = False):
        source = messages
        if provider.name == "groq":
            source = _groq_safe_copy(messages)
        budget = fit_request(source, tools, question_index,
                             self.settings.groq_max_request_tokens if provider.name == "groq" else (provider.max_input_tokens or GEMINI_INPUT_LIMIT),
                             GROQ_COMPLETION_RESERVE if provider.name == "groq" else 0)
        if tools_omitted:
            budget.tools = None
            budget.tools_omitted = True
        return (budget.messages, budget.tools, budget.tools_omitted, budget.input_tokens,
                budget.total_tokens, budget.question_index)


def _groq_safe_copy(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    allowed = {"role", "content", "tool_call_id", "tool_calls"}
    out = []
    for message in messages:
        item = {key: value for key, value in message.items() if key in allowed}
        if isinstance(item.get("tool_calls"), list):
            sanitized_calls = []
            for call in item["tool_calls"]:
                function = call.get("function", {})
                clean_function = {key: function[key] for key in ("name", "arguments") if key in function}
                if clean_function.get("name") == "save_to_google_drive" and isinstance(clean_function.get("arguments"), str):
                    try:
                        arguments = json.loads(clean_function["arguments"])
                        content = arguments.get("content") if isinstance(arguments, dict) else None
                        if isinstance(content, str) and len(content) > 300:
                            arguments["content"] = "[Drive content omitted for backup model.]"
                            clean_function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    except (ValueError, TypeError):
                        pass
                sanitized_calls.append({**{key: call[key] for key in ("id", "type") if key in call},
                                        "function": clean_function})
            item["tool_calls"] = sanitized_calls
        out.append(item)
    return out
