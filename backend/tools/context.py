from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from backend.settings import Settings


@dataclass(slots=True)
class ToolContext:
    settings: Settings
    request_id: str
    timezone: str
    allowed_urls: set[str] = field(default_factory=set)
    page_sources: list[dict[str, Any]] = field(default_factory=list)
    search_sources: list[dict[str, Any]] = field(default_factory=list)
    dns_resolver: Callable[[str], Any] | None = None
    search_transport_factory: Callable[[], httpx.AsyncBaseTransport] | None = None
    page_transport_factory: Callable[[str, str, int], httpx.AsyncBaseTransport] | None = None
    google_tokens: dict[str, Any] | None = None
    google_service_factory: Callable[[str, Any], Any] | None = None

