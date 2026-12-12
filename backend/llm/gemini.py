from __future__ import annotations

import httpx2

from backend.llm.base import ChatProvider, make_openai_client
from backend.settings import Settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def create_gemini_provider(
    settings: Settings, *, http_client: httpx2.AsyncClient | None = None
) -> ChatProvider:
    if not settings.gemini_api_key:
        raise ValueError("Gemini is not configured.")
    return ChatProvider(
        name="gemini",
        model=settings.gemini_model,
        client=make_openai_client(
            api_key=settings.gemini_api_key,
            base_url=GEMINI_BASE_URL,
            http_client=http_client,
        ),
        max_input_tokens=60_000,
    )
