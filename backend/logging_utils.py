from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

APPROVED_FIELDS = frozenset({"request_id", "route", "status", "duration_ms", "provider", "model", "tool_names", "steps", "exception_class", "file", "line", "error_code"})
APPROVED_EVENTS = frozenset({"request_complete", "provider_switch", "provider_failure", "provider_exception", "exception"})
QUIET_LIBRARY_LOGGERS = ("openai", "httpx", "httpx2")


class PrivacyFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if record.name.startswith("backend") and isinstance(getattr(record, "appa_fields", None), dict):
            fields = {key: value for key, value in record.appa_fields.items() if key in APPROVED_FIELDS}
            return " ".join([record.getMessage(), *(f"{key}={json.dumps(value, ensure_ascii=True)}" for key, value in sorted(fields.items()))])
        exception_class = record.exc_info[0].__name__ if record.exc_info else "none"
        return f"{record.name} {record.levelname} exception_class={exception_class}"


def configure_logging() -> None:
    root = logging.getLogger()
    if not any(getattr(handler, "_appa_privacy_handler", False) for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(PrivacyFormatter())
        handler._appa_privacy_handler = True
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    for name in QUIET_LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    # Uvicorn's default access format includes the full query string. OAuth
    # callbacks carry a one-use authorization code and state in that string.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.disabled = True


def log_event(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    if event not in APPROVED_EVENTS or set(fields) - APPROVED_FIELDS:
        raise ValueError("Unapproved log event or fields.")
    logger.log(level, event, extra={"appa_fields": dict(fields)})


def log_exception(logger: logging.Logger, exc: BaseException, *, request_id: str,
                  event: str = "exception", level: int = logging.ERROR, **fields: Any) -> None:
    tb = exc.__traceback__
    frame = tb
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    log_event(logger, event, level=level, request_id=request_id,
              exception_class=type(exc).__name__,
              file=Path(frame.tb_frame.f_code.co_filename).name if frame else "unknown",
              line=frame.tb_lineno if frame else 0, **fields)
