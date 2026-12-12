from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx2
from openai import AsyncOpenAI


@dataclass(slots=True)
class ChatProvider:
    name: str
    model: str
    client: AsyncOpenAI
    max_input_tokens: int | None = None

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        reasoning_effort: str | None = None,
        max_completion_tokens: int | None = None,
    ):
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            request["tools"] = tools
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        if max_completion_tokens is not None:
            request["max_completion_tokens"] = max_completion_tokens
        return await self.client.chat.completions.create(**request)

    async def close(self) -> None:
        await self.client.close()


def make_openai_client(
    *,
    api_key: str,
    base_url: str,
    http_client: httpx2.AsyncClient | None = None,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60.0,
        max_retries=0,
        http_client=http_client,
    )


def tool_call_payload(tool_call: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments,
        },
    }
    extra = getattr(tool_call, "extra_content", None)
    if extra is None:
        model_extra = getattr(tool_call, "model_extra", None) or {}
        extra = model_extra.get("extra_content")
    if extra is not None:
        if hasattr(extra, "model_dump"):
            extra = extra.model_dump(exclude_none=True)
        payload["extra_content"] = extra
    return payload
