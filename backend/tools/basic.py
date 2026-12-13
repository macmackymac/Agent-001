from __future__ import annotations

import ast
import datetime as dt
import math
import operator
from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo, available_timezones

TOOL_ERROR = "TOOL_ERROR:"
MAX_RESULT = 10**1000
MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class ToolInputError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    content: str
    failed: bool = False
    counts_as_failure: bool = False
    label: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    retry_after: float | None = None


def _bounded(value: int | float) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError
    if abs(value) > MAX_RESULT:
        raise ValueError
    return value


def _eval_node(node: ast.AST, *, remaining_nodes: list[int]) -> int | float:
    remaining_nodes[0] -= 1
    if remaining_nodes[0] < 0:
        raise ValueError
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        return _bounded(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval_node(node.left, remaining_nodes=remaining_nodes)
        right = _eval_node(node.right, remaining_nodes=remaining_nodes)
        if type(left) is int and type(right) is int:
            if isinstance(node.op, ast.Add):
                if right > 0 and left > MAX_RESULT - right:
                    raise ValueError
                if right < 0 and left < -MAX_RESULT - right:
                    raise ValueError
            elif isinstance(node.op, ast.Sub):
                if right < 0 and left > MAX_RESULT + right:
                    raise ValueError
                if right > 0 and left < -MAX_RESULT + right:
                    raise ValueError
        if isinstance(node.op, ast.Mult) and type(left) is int and type(right) is int:
            if left and right and abs(left) > MAX_RESULT // abs(right):
                raise ValueError
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError
            if left == 0 and right <= 0:
                raise ZeroDivisionError
            if type(left) is int and type(right) is int and right > 0:
                powered = 1
                for _ in range(right):
                    if left and abs(powered) > MAX_RESULT // abs(left):
                        raise ValueError
                    powered *= left
                return _bounded(powered)
        return _bounded(_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _bounded(_OPS[type(node.op)](_eval_node(node.operand, remaining_nodes=remaining_nodes)))
    raise ValueError


def calculate(expression: str) -> str:
    if not isinstance(expression, str) or not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        return f"{TOOL_ERROR} expression must be 1 to 200 characters."
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree.body, remaining_nodes=[100]))
    except ZeroDivisionError:
        return f"{TOOL_ERROR} division by zero."
    except (ValueError, OverflowError, SyntaxError, TypeError, RecursionError):
        return f"{TOOL_ERROR} calculation failed or exceeded its limits."


def get_current_time(timezone: str = "UTC", *, now: dt.datetime | None = None) -> str:
    if not isinstance(timezone, str) or timezone not in available_timezones():
        return f"{TOOL_ERROR} unknown timezone."
    try:
        current = now or dt.datetime.now(dt.timezone.utc)
        local = current.astimezone(ZoneInfo(timezone))
        return local.strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)")
    except (ValueError, OverflowError):
        return f"{TOOL_ERROR} could not read the time."
