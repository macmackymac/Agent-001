from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class BudgetResult:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    input_tokens: int
    total_tokens: int
    tools_omitted: bool


class BudgetExceeded(ValueError):
    pass


def estimate_tokens(value: str) -> int:
    ascii_chars = sum(ord(char) <= 127 for char in value)
    other_chars = len(value) - ascii_chars
    return math.ceil(ascii_chars / 3.5 + other_chars)


def estimate_request_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    payload: dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = tools
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return estimate_tokens(serialized)


def fit_request(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    max_request_tokens: int,
    completion_reserve: int = 0,
) -> BudgetResult:
    """Trim context in the documented order while preserving message pairing."""
    fitted = copy.deepcopy(messages)
    fitted_tools = copy.deepcopy(tools) if tools else None

    def total() -> int:
        return estimate_request_tokens(fitted, fitted_tools) + completion_reserve

    if total() <= max_request_tokens:
        input_tokens = estimate_request_tokens(fitted, fitted_tools)
        return BudgetResult(
            fitted, fitted_tools, input_tokens, input_tokens + completion_reserve, False
        )

    current_user = next(
        (
            index
            for index in range(len(fitted) - 1, -1, -1)
            if fitted[index].get("role") == "user"
        ),
        None,
    )
    system_indices = {
        index for index, message in enumerate(fitted)
        if message.get("role") == "system"
    }
    history_indices = [
        index
        for index, message in enumerate(fitted)
        if index not in system_indices
        and index != current_user
        and message.get("role") != "tool"
    ]
    tool_result_indices = [
        index for index, message in enumerate(fitted)
        if message.get("role") == "tool"
    ]
    newest_indices = [current_user] if current_user is not None else []

    for candidates in (history_indices, tool_result_indices, newest_indices):
        for index in candidates:
            message = fitted[index]
            content = message.get("content")
            while isinstance(content, str) and content and total() > max_request_tokens:
                new_length = len(content) // 2
                if index == current_user and new_length == 0:
                    new_length = 1
                if new_length == len(content):
                    break
                content = content[:new_length]
                message["content"] = content

    tools_omitted = False
    if total() > max_request_tokens and fitted_tools is not None:
        fitted_tools = None
        tools_omitted = True

    if total() > max_request_tokens:
        raise BudgetExceeded("The request cannot fit within the provider budget.")

    input_tokens = estimate_request_tokens(fitted, fitted_tools)
    return BudgetResult(
        fitted,
        fitted_tools,
        input_tokens,
        input_tokens + completion_reserve,
        tools_omitted,
    )


def halve_context_for_retry(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reduce history and tool results for one 400/413 retry, preserving system and question."""
    reduced = copy.deepcopy(messages)
    current_user = next(
        (
            index
            for index in range(len(reduced) - 1, -1, -1)
            if reduced[index].get("role") == "user"
        ),
        None,
    )
    for index, message in enumerate(reduced):
        if message.get("role") == "system" or index == current_user:
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = content[: len(content) // 2]
    return reduced


def sanitize_messages_for_groq(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cleaned = copy.deepcopy(messages)
    for message in cleaned:
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            message["tool_calls"] = [
                {key: value for key, value in call.items() if key != "extra_content"}
                for call in tool_calls
            ]
    return cleaned
