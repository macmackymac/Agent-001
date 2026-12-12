from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import httpx2

from backend.agent.budget import (
    BudgetExceeded,
    fit_request,
    halve_context_for_retry,
    sanitize_messages_for_groq,
)
from backend.errors import AppError
from backend.llm.base import ChatProvider
from backend.llm.gemini import create_gemini_provider
from backend.llm.groq import create_groq_provider
from backend.logging_utils import configure_library_logging, log_event, log_exception
from backend.settings import Settings

GROQ_COMPLETION_RESERVE = 1200
GEMINI_INPUT_LIMIT = 60_000
LLM_UNAVAILABLE_MESSAGE = "The AI services are busy. Try again in a minute."


@dataclass(slots=True)
class LLMResult:
    provider: str
    model: str
    completion: Any
    switches: tuple[tuple[str, str], ...]
    tools_omitted: bool = False
    input_tokens: int = 0
    total_tokens: int = 0


class LLMChain:
    def __init__(
        self,
        settings: Settings,
        providers: list[ChatProvider] | None = None,
        *,
        http_clients: dict[str, httpx2.AsyncClient] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        configure_library_logging()
        self.settings = settings
        self.logger = logger or logging.getLogger("backend.llm.chain")
        self.providers = providers if providers is not None else self._build_providers(http_clients or {})
        self.active_index = 0

    def _build_providers(
        self, http_clients: dict[str, httpx2.AsyncClient]
    ) -> list[ChatProvider]:
        providers: list[ChatProvider] = []
        if self.settings.gemini_api_key:
            providers.append(
                create_gemini_provider(
                    self.settings, http_client=http_clients.get("gemini")
                )
            )
        if self.settings.groq_api_key:
            providers.append(
                create_groq_provider(
                    self.settings, http_client=http_clients.get("groq")
                )
            )
        return providers

    async def close(self) -> None:
        for provider in self.providers:
            await provider.close()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        request_id: str = "r_unknown",
    ) -> LLMResult:
        if not self.providers:
            raise AppError(503, "not_configured", "No AI service is configured.")

        original_messages = deepcopy(messages)
        original_tools = deepcopy(tools) if tools else None
        switches: list[tuple[str, str]] = []
        last_error: Exception | None = None
        start_index = min(self.active_index, len(self.providers) - 1)

        for provider_index in range(start_index, len(self.providers)):
            provider = self.providers[provider_index]
            try:
                sent_messages, sent_tools, input_tokens, total_tokens, omitted = (
                    self._prepare(provider, original_messages, original_tools)
                )
                try:
                    completion = await self._call(provider, sent_messages, sent_tools)
                except Exception as exc:
                    retry_status = _status_code(exc)
                    if retry_status not in (400, 413):
                        raise
                    log_exception(
                        self.logger,
                        exc,
                        request_id=request_id,
                        event="provider_exception",
                        level=logging.WARNING,
                        provider=provider.name,
                        model=provider.model,
                        status=retry_status,
                        error_code=_error_code(retry_status),
                    )
                    retry_messages = halve_context_for_retry(sent_messages)
                    retry_tools = deepcopy(sent_tools)
                    sent_messages, sent_tools, input_tokens, total_tokens, omitted = (
                        self._prepare(provider, retry_messages, retry_tools)
                    )
                    completion = await self._call(provider, sent_messages, sent_tools)
            except BudgetExceeded as exc:
                last_error = exc
                log_exception(
                    self.logger,
                    exc,
                    request_id=request_id,
                    event="provider_exception",
                    level=logging.WARNING,
                    provider=provider.name,
                    model=provider.model,
                    error_code="budget_exceeded",
                )
                continue
            except Exception as exc:
                last_error = exc
                status = _status_code(exc)
                log_exception(
                    self.logger,
                    exc,
                    request_id=request_id,
                    event="provider_exception",
                    level=logging.WARNING,
                    provider=provider.name,
                    model=provider.model,
                    status=status,
                    error_code=_error_code(status),
                )
                if provider_index + 1 < len(self.providers):
                    next_provider = self.providers[provider_index + 1]
                    if provider.name != next_provider.name:
                        switches.append((provider.name, next_provider.name))
                        log_event(
                            self.logger,
                            "provider_switch",
                            request_id=request_id,
                            provider=next_provider.name,
                            model=next_provider.model,
                            status=status,
                            error_code=_error_code(status),
                        )
                continue

            self.active_index = provider_index
            return LLMResult(
                provider=provider.name,
                model=provider.model,
                completion=completion,
                switches=tuple(switches),
                tools_omitted=omitted,
                input_tokens=input_tokens,
                total_tokens=total_tokens,
            )

        if last_error is None:
            raise AppError(503, "not_configured", "No AI service is configured.")
        raise AppError(503, "llm_unavailable", LLM_UNAVAILABLE_MESSAGE) from None

    async def _call(
        self,
        provider: ChatProvider,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ):
        if provider.name == "groq":
            return await provider.complete(
                messages,
                tools,
                reasoning_effort="low",
                max_completion_tokens=GROQ_COMPLETION_RESERVE,
            )
        return await provider.complete(messages, tools)

    def _prepare(
        self,
        provider: ChatProvider,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int, int, bool]:
        if provider.name == "groq":
            clean_messages = sanitize_messages_for_groq(messages)
            budget = fit_request(
                clean_messages,
                tools,
                max_request_tokens=self.settings.groq_max_request_tokens,
                completion_reserve=GROQ_COMPLETION_RESERVE,
            )
            return (
                budget.messages,
                budget.tools,
                budget.input_tokens,
                budget.total_tokens,
                budget.tools_omitted,
            )

        budget = fit_request(
            messages,
            tools,
            max_request_tokens=provider.max_input_tokens or GEMINI_INPUT_LIMIT,
        )
        return (
            budget.messages,
            budget.tools,
            budget.input_tokens,
            budget.total_tokens,
            budget.tools_omitted,
        )


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def _error_code(status: int | None) -> str | None:
    if status in (401, 403):
        return "provider_auth"
    if status == 404:
        return "provider_model_not_found"
    if status is not None:
        return f"provider_http_{status}"
    return "provider_connection"
