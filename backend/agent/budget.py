from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any

CUT_MARKER = "\n[Cut to fit]"


@dataclass(slots=True)
class BudgetResult:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    question_index: int
    input_tokens: int
    total_tokens: int
    tools_omitted: bool


class QuestionTooLong(ValueError):
    pass


# Kept as an alias for the step 2 chain while it adopts QuestionTooLong.
BudgetExceeded = QuestionTooLong


def estimate_tokens(value: str) -> int:
    return math.ceil(_text_units(value) / 7)


def estimate_request_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    message_json = [_serialize(message) for message in messages]
    tools_json = _serialize(tools) if tools else None
    return math.ceil(_payload_units(message_json, tools_json) / 7)


def fit_request(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    question_index: int,
    max_request_tokens: int,
    reserve: int = 0,
) -> BudgetResult:
    """Fit a request without modifying its system prompt, question, or current calls."""
    if not 0 <= question_index < len(messages):
        raise ValueError("question_index is outside the message list.")
    if messages[question_index].get("role") != "user":
        raise ValueError("question_index must identify the new user question.")

    serialized_messages = [_serialize(message) for message in messages]
    serialized_tools = _serialize(tools) if tools else None
    attempts = ((tools, 300, False), (None, 300, bool(tools)), (None, 0, bool(tools)))
    for candidate_tools, floor, omitted in attempts:
        try:
            return _fit_once(
                messages,
                candidate_tools,
                question_index=question_index,
                max_request_tokens=max_request_tokens,
                reserve=reserve,
                floor=floor,
                tools_omitted=omitted,
                serialized_messages=serialized_messages,
                serialized_tools=serialized_tools if candidate_tools else None,
            )
        except QuestionTooLong:
            continue
    raise QuestionTooLong(
        "This question is too long for the provider budget."
    )


def _fit_once(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    question_index: int,
    max_request_tokens: int,
    reserve: int,
    floor: int,
    tools_omitted: bool,
    serialized_messages: list[str],
    serialized_tools: str | None,
) -> BudgetResult:
    limit_units = 7 * (max_request_tokens - reserve)
    if limit_units < 0:
        raise QuestionTooLong("The request budget is smaller than its reserve.")

    serialized = serialized_messages
    message_units = [_text_units(item) for item in serialized]
    tools_units = _text_units(serialized_tools) if serialized_tools is not None else 0

    system_indices = [
        index for index, message in enumerate(messages)
        if message.get("role") == "system"
    ]
    history_indices = [
        index for index in range(question_index)
        if index not in system_indices
    ]
    current_indices = [
        index for index in range(question_index + 1, len(messages))
        if index not in system_indices
    ]
    protected_indices = sorted(
        system_indices + [question_index] + current_indices
    )

    base_units = _payload_units(
        [serialized[index] for index in protected_indices],
        serialized_tools,
    )
    room = limit_units - base_units

    if room >= 0:
        turns = _split_turns(history_indices, messages)
        kept_history: list[int] = []
        for turn in reversed(turns):
            turn_units = sum(message_units[index] + _text_units(",") for index in turn)
            if turn_units > room:
                break
            room -= turn_units
            kept_history.extend(turn)
        selected = sorted(protected_indices + kept_history)
        fitted_messages = [messages[index] for index in selected]
        fitted_question_index = sum(index < question_index for index in selected)
        input_tokens = math.ceil(
            _payload_units(
                [serialized[index] for index in selected],
                serialized_tools,
            )
            / 7
        )
        return BudgetResult(
            messages=fitted_messages,
            tools=copy.deepcopy(tools) if tools else None,
            question_index=fitted_question_index,
            input_tokens=input_tokens,
            total_tokens=input_tokens + reserve,
            tools_omitted=tools_omitted,
        )

    # With no room for the protected part, history is discarded before page text.
    fitted_messages = [messages[index] for index in protected_indices]
    original_indices = protected_indices[:]
    fitted_serialized = [serialized[index] for index in protected_indices]
    fitted_units = [message_units[index] for index in protected_indices]
    total_units = _payload_units(fitted_serialized, serialized_tools)

    for position, original_index in enumerate(original_indices):
        if total_units <= limit_units:
            break
        message = messages[original_index]
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str) or len(content) <= floor:
            continue

        old_message_units = fitted_units[position]
        wrapper_units = old_message_units - _json_string_units(content)
        target_message_units = old_message_units - (total_units - limit_units)
        prefix_length = _largest_prefix_that_fits(
            content,
            marker=CUT_MARKER,
            floor=floor,
            target_units=target_message_units,
            wrapper_units=wrapper_units,
        )
        if prefix_length is None:
            prefix_length = floor
        replacement = content[:prefix_length] + CUT_MARKER
        updated = dict(message)
        updated["content"] = replacement
        updated_json = _serialize(updated)
        updated_units = _text_units(updated_json)
        if updated_units >= old_message_units:
            continue

        fitted_messages[position] = updated
        fitted_serialized[position] = updated_json
        fitted_units[position] = updated_units
        total_units += updated_units - old_message_units

    if total_units > limit_units:
        raise QuestionTooLong("The protected request content exceeds the budget.")

    fitted_question_index = sum(index < question_index for index in original_indices)
    input_tokens = math.ceil(total_units / 7)
    return BudgetResult(
        messages=fitted_messages,
        tools=copy.deepcopy(tools) if tools else None,
        question_index=fitted_question_index,
        input_tokens=input_tokens,
        total_tokens=input_tokens + reserve,
        tools_omitted=tools_omitted,
    )


def _split_turns(
    history_indices: list[int], messages: list[dict[str, Any]]
) -> list[list[int]]:
    turns: list[list[int]] = []
    active: list[int] = []
    seen_user = False
    for index in history_indices:
        role = messages[index].get("role")
        if role == "user":
            if active:
                turns.append(active)
            active = [index]
            seen_user = True
        elif active:
            active.append(index)
        elif not seen_user:
            # Leading assistant/tool context belongs to its own complete turn.
            active = [index]
        else:
            # A non-user message after a completed turn remains with that turn.
            turns.append([index])
    if active:
        turns.append(active)
    return turns


def _largest_prefix_that_fits(
    content: str,
    *,
    marker: str,
    floor: int,
    target_units: int,
    wrapper_units: int,
) -> int | None:
    marker_units = _json_string_units(marker)
    prefix_units = 0
    best: int | None = None
    for index, character in enumerate(content, start=1):
        prefix_units += _json_character_units(character)
        if index < floor:
            continue
        candidate_units = wrapper_units + 4 + prefix_units + marker_units - 4
        if candidate_units <= target_units:
            best = index
        else:
            break
    return best


def _payload_units(
    serialized_messages: list[str],
    serialized_tools: str | None,
) -> int:
    # These are the exact compact JSON punctuation characters around both parts.
    total = _text_units('{"messages":[')
    total += sum(_text_units(item) for item in serialized_messages)
    total += max(0, len(serialized_messages) - 1) * _text_units(",")
    total += _text_units("]")
    if serialized_tools is not None:
        total += _text_units(',"tools":')
        total += _text_units(serialized_tools)
    total += _text_units("}")
    return total


def _serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _text_units(value: str) -> int:
    return sum(2 if ord(character) <= 127 else 7 for character in value)


def _json_string_units(value: str) -> int:
    return 4 + sum(_json_character_units(character) for character in value)


def _json_character_units(character: str) -> int:
    codepoint = ord(character)
    if character in {'"', "\\"}:
        return 4
    if character in {"\b", "\f", "\n", "\r", "\t"}:
        return 4
    if codepoint < 0x20:
        return 12
    return 2 if codepoint <= 0x7F else 7


def halve_context_for_retry(
    messages: list[dict[str, Any]],
    question_index: int,
) -> tuple[list[dict[str, Any]], int]:
    """Remove oldest complete turns to halve history and halve current tool results."""
    if not 0 <= question_index < len(messages):
        raise ValueError("question_index is outside the message list.")
    history_indices = [
        index
        for index in range(question_index)
        if messages[index].get("role") != "system"
    ]
    turns = _split_turns(history_indices, messages)
    serialized_history = [_serialize(messages[index]) for index in history_indices]
    history_size = sum(_text_units(item) for item in serialized_history)
    target_size = history_size // 2
    kept_turns = [turn[:] for turn in turns]
    while kept_turns:
        kept_indices = [index for turn in kept_turns for index in turn]
        kept_size = sum(_text_units(_serialize(messages[index])) for index in kept_indices)
        if kept_size <= target_size:
            break
        kept_turns.pop(0)

    kept_history = {index for turn in kept_turns for index in turn}
    selected = [
        index
        for index in range(len(messages))
        if index not in history_indices or index in kept_history
    ]
    new_question_index = sum(index < question_index for index in selected)
    output: list[dict[str, Any]] = []
    for index in selected:
        message = messages[index]
        if index > question_index and message.get("role") == "tool":
            content = message.get("content")
            if isinstance(content, str):
                source = content.removesuffix(CUT_MARKER)
                output_length = max(len(CUT_MARKER), len(content) // 2)
                prefix_length = max(0, output_length - len(CUT_MARKER))
                message = dict(message)
                message["content"] = source[:prefix_length] + CUT_MARKER
        output.append(message)
    return output, new_question_index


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

