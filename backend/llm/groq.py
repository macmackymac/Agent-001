from __future__ import annotations

import httpx2

from backend.llm.base import ChatProvider, make_openai_client
from backend.settings import Settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def create_groq_provider(
    settings: Settings, *, http_client: httpx2.AsyncClient | None = None
) -> ChatProvider:
    if not settings.groq_api_key:
        raise ValueError("Groq is not configured.")
    return ChatProvider(
        name="groq",
        model=settings.groq_model,
        client=make_openai_client(
            api_key=settings.groq_api_key,
            base_url=GROQ_BASE_URL,
            http_client=http_client,
        ),
    )
