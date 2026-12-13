from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import json
import logging
from typing import Any, Callable
from zoneinfo import available_timezones

from backend.logging_utils import log_exception
from backend.tools.basic import TOOL_ERROR, ToolOutcome, calculate, get_current_time
from backend.tools.context import ToolContext
from backend.tools.read_page import read_page
from backend.tools.search import search_web
from backend.tools.google import execute_google_tool

GOOGLE_TOOL_NAMES = frozenset({"read_recent_emails", "get_calendar_events", "save_to_google_drive"})

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for recent and factual information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 300},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read the main text of a page from a search or supplied by the user.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "minLength": 1, "maxLength": 2000}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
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
    {
        "type": "function", "function": {
            "name": "read_recent_emails",
            "description": "List unread email sender and subject metadata only.",
            "parameters": {"type": "object", "properties": {
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}},
                "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function", "function": {
            "name": "get_calendar_events",
            "description": "List upcoming calendar event start times and titles.",
            "parameters": {"type": "object", "properties": {
                "max_results": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10}},
                "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function", "function": {
            "name": "save_to_google_drive",
            "description": "Create a new plain text file in Google Drive without overwriting.",
            "parameters": {"type": "object", "properties": {
                "filename": {"type": "string", "minLength": 1, "maxLength": 120},
                "content": {"type": "string", "maxLength": 204800}},
                "required": ["filename", "content"], "additionalProperties": False},
        },
    },
]

TOOL_NAMES = frozenset(schema["function"]["name"] for schema in TOOL_SCHEMAS)
_NO_FAILURE_COUNT = frozenset({"unknown", "invalid_arguments", "refused", "limit", "cached", "read_page"})
TOOL_TIMEOUT_SECONDS = 20


def schemas_for(enabled: set[str] | None = None) -> list[dict[str, Any]]:
    import copy
    names = enabled if enabled is not None else TOOL_NAMES - GOOGLE_TOOL_NAMES
    return copy.deepcopy([schema for schema in TOOL_SCHEMAS if schema["function"]["name"] in names])


def _has_surrogate(value: Any) -> bool:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return False
        except UnicodeEncodeError:
            return True
    if isinstance(value, dict):
        try:
            return any(_has_surrogate(key) or _has_surrogate(item) for key, item in value.items())
        except RecursionError:
            return True
    if isinstance(value, list):
        try:
            return any(_has_surrogate(item) for item in value)
        except RecursionError:
            return True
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
    if name == "search_web":
        query = arguments.get("query")
        max_results = arguments.get("max_results", 5)
        if (set(arguments) - {"query", "max_results"} or not isinstance(query, str)
                or not 1 <= len(query) <= 300 or not query.strip()
                or type(max_results) is not int or not 1 <= max_results <= 8):
            return None
        return {"query": query, "max_results": max_results}
    if name == "read_page":
        url = arguments.get("url")
        if set(arguments) != {"url"} or not isinstance(url, str) or not 1 <= len(url) <= 2000:
            return None
        return {"url": url}
    if name in {"read_recent_emails", "get_calendar_events"}:
        max_results = arguments.get("max_results", 5 if name == "read_recent_emails" else 10)
        upper = 10 if name == "read_recent_emails" else 20
        if set(arguments) - {"max_results"} or type(max_results) is not int or not 1 <= max_results <= upper:
            return None
        return {"max_results": max_results}
    if name == "save_to_google_drive":
        filename, content = arguments.get("filename"), arguments.get("content")
        if (set(arguments) != {"filename", "content"} or not isinstance(filename, str)
                or not isinstance(content, str) or not 1 <= len(filename) <= 120
                or "/" in filename or "\\" in filename or len(content.encode("utf-8")) > 200 * 1024):
            return None
        return {"filename": filename, "content": content}
    return None


async def execute_tool(
    name: str,
    raw_arguments: str,
    *,
    default_timezone: str,
    now: dt.datetime,
    executor: Callable[[str, dict[str, Any]], Any] | None = None,
    context: ToolContext | None = None,
    timeout: float = TOOL_TIMEOUT_SECONDS,
) -> ToolOutcome:
    if name not in TOOL_NAMES:
        return ToolOutcome(f"{TOOL_ERROR} unknown tool.", failed=True, counts_as_failure=False, label="Using tool")
    label = {
        "calculate": "Calculating",
        "get_current_time": "Getting current time",
        "search_web": "Searching the web",
        "read_page": "Reading page",
        "read_recent_emails": "Reading recent email metadata",
        "get_calendar_events": "Reading calendar events",
        "save_to_google_drive": "Saving a file to Google Drive",
    }[name]
    try:
        parsed = json.loads(raw_arguments if raw_arguments.strip() else "{}")
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        return ToolOutcome(f"{TOOL_ERROR} invalid tool arguments.", failed=True, counts_as_failure=False,
                           label=label)
    arguments = _valid_arguments(name, parsed, default_timezone)
    if arguments is None:
        return ToolOutcome(f"{TOOL_ERROR} invalid tool arguments.", failed=True, counts_as_failure=False, label=label)

    async def run() -> str | ToolOutcome:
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
        if name == "get_current_time":
            return await asyncio.to_thread(get_current_time, arguments["timezone"], now=now)
        if context is None:
            return ToolOutcome(f"{TOOL_ERROR} tool context is unavailable.", failed=True,
                               counts_as_failure=False, label=label)
        if name == "search_web":
            return await search_web(arguments["query"], arguments["max_results"], context=context, now=now)
        if name in GOOGLE_TOOL_NAMES:
            return await execute_google_tool(name, arguments, context, now)
        return await read_page(arguments["url"], context)

    try:
        value = await asyncio.wait_for(run(), timeout=min(TOOL_TIMEOUT_SECONDS, max(0.0, timeout)))
    except TimeoutError:
        return ToolOutcome(f"{TOOL_ERROR} tool timed out.", failed=True, counts_as_failure=True, label=label)
    except Exception as exc:
        if context is not None:
            log_exception(logging.getLogger("backend.tools.registry"), exc, request_id=context.request_id,
                          level=logging.WARNING, error_code="tool_failure")
        return ToolOutcome(f"{TOOL_ERROR} tool failed.", failed=True, counts_as_failure=True, label=label)
    if isinstance(value, ToolOutcome):
        return value
    failed = value.startswith(TOOL_ERROR)
    return ToolOutcome(value, failed=failed, counts_as_failure=failed and name not in _NO_FAILURE_COUNT,
                       label=label)
