from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import json
from typing import Any, Callable
from zoneinfo import available_timezones

from backend.tools.basic import TOOL_ERROR, ToolInputError, ToolOutcome, calculate, get_current_time

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a numeric arithmetic expression exactly.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Arithmetic using numbers and + - * / // % **."}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in an IANA timezone.",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string", "description": "IANA timezone name. Defaults to the user's timezone."}},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES = frozenset(schema["function"]["name"] for schema in TOOL_SCHEMAS)
_NO_FAILURE_COUNT = frozenset({"unknown", "invalid_arguments", "refused", "limit", "cached"})
TOOL_TIMEOUT_SECONDS = 20


def schemas_for(enabled: set[str] | None = None) -> list[dict[str, Any]]:
    import copy
    names = enabled if enabled is not None else TOOL_NAMES
    return copy.deepcopy([schema for schema in TOOL_SCHEMAS if schema["function"]["name"] in names])


def _has_surrogate(value: Any) -> bool:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return False
        except UnicodeEncodeError:
            return True
    if isinstance(value, dict):
        return any(_has_surrogate(key) or _has_surrogate(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_surrogate(item) for item in value)
    return False


def _valid_arguments(name: str, arguments: Any, default_timezone: str) -> dict[str, Any] | None:
    if not isinstance(arguments, dict) or _has_surrogate(arguments):
        return None
    if name == "calculate":
        if set(arguments) != {"expression"}:
            return None
        expression = arguments["expression"]
        if not isinstance(expression, str) or not expression or len(expression) > 200:
            return None
        return {"expression": expression}
    if name == "get_current_time":
        if set(arguments) - {"timezone"}:
            return None
        timezone = arguments.get("timezone", default_timezone)
        if not isinstance(timezone, str) or timezone not in available_timezones():
            return None
        return {"timezone": timezone}
    return None


async def execute_tool(
    name: str,
    raw_arguments: str,
    *,
    default_timezone: str,
    now: dt.datetime,
    executor: Callable[[str, dict[str, Any]], Any] | None = None,
) -> ToolOutcome:
    if name not in TOOL_NAMES:
        return ToolOutcome(f"{TOOL_ERROR} unknown tool.", failed=True, counts_as_failure=False, label="Using tool")
    try:
        parsed = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        return ToolOutcome(f"{TOOL_ERROR} invalid tool arguments.", failed=True, counts_as_failure=False,
                           label="Calculating" if name == "calculate" else "Getting current time")
    arguments = _valid_arguments(name, parsed, default_timezone)
    label = "Calculating" if name == "calculate" else "Getting current time"
    if arguments is None:
        return ToolOutcome(f"{TOOL_ERROR} invalid tool arguments.", failed=True, counts_as_failure=False, label=label)

    async def run() -> str:
        if executor is not None:
            if inspect.iscoroutinefunction(executor):
                value = await executor(name, arguments)
            else:
                value = await asyncio.to_thread(executor, name, arguments)
            if inspect.isawaitable(value):
                value = await value
            return str(value)
        if name == "calculate":
            return await asyncio.to_thread(calculate, arguments["expression"])
        return await asyncio.to_thread(get_current_time, arguments["timezone"], now=now)

    try:
        value = await asyncio.wait_for(run(), timeout=TOOL_TIMEOUT_SECONDS)
    except TimeoutError:
        return ToolOutcome(f"{TOOL_ERROR} tool timed out.", failed=True, counts_as_failure=True, label=label)
    except Exception:
        return ToolOutcome(f"{TOOL_ERROR} tool failed.", failed=True, counts_as_failure=True, label=label)
    failed = value.startswith(TOOL_ERROR)
    return ToolOutcome(value, failed=failed, counts_as_failure=failed and name not in _NO_FAILURE_COUNT,
                       label=label)
