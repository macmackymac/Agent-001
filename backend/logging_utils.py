from __future__ import annotations

import logging
from pathlib import Path
from types import TracebackType
from typing import Any

APPROVED_FIELDS = frozenset(
    {
        "request_id",
        "route",
        "status",
        "duration_ms",
        "provider",
        "model",
        "tool_names",
        "steps",
        "exception_class",
        "file",
        "line",
        "error_code",
    }
)
APPROVED_EVENTS = frozenset(
    {
        "request_complete",
        "provider_switch",
        "provider_failure",
        "provider_exception",
        "exception",
    }
)
QUIET_LIBRARY_LOGGERS = ("openai", "httpx", "httpx2")


def configure_library_logging() -> None:
    for name in QUIET_LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    if event not in APPROVED_EVENTS:
        raise ValueError("Unapproved log event.")
    unknown = set(fields) - APPROVED_FIELDS
    if unknown:
        raise ValueError("Unapproved log fields.")
    logger.log(level, event, extra={"appa_fields": dict(fields)})


def log_exception(
    logger: logging.Logger,
    exc: BaseException,
    *,
    request_id: str,
    event: str = "exception",
    level: int = logging.ERROR,
    **fields: Any,
) -> None:
    tb: TracebackType | None = exc.__traceback__
    frame = tb
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    file_name = Path(frame.tb_frame.f_code.co_filename).name if frame else "unknown"
    line_number = frame.tb_lineno if frame else 0
    log_event(
        logger,
        event,
        level=level,
        request_id=request_id,
        exception_class=type(exc).__name__,
        file=file_name,
        line=line_number,
        **fields,
    )
