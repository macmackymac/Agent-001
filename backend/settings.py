from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    app_env: str
    app_base_url: str
    app_password: str
    session_secret: str
    cookie_encryption_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_search_model: str = "openai/gpt-oss-120b"
    groq_max_request_tokens: int = 7000
    google_client_id: str = ""
    google_client_secret: str = ""
    appa_inbox_repo: str = ""
    appa_inbox_token: str = ""
    appa_inbox_folder: str = "selftest/inbox"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_env=os.environ.get("APP_ENV", "production"),
            app_base_url=os.environ.get("APP_BASE_URL", ""),
            app_password=os.environ.get("APP_PASSWORD", ""),
            session_secret=os.environ.get("SESSION_SECRET", ""),
            cookie_encryption_key=os.environ.get("COOKIE_ENCRYPTION_KEY", ""),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get(
                "GEMINI_MODEL", "gemini-3.5-flash-lite"
            ),
            groq_api_key=os.environ.get("GROQ_API_KEY", ""),
            groq_model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            groq_search_model=os.environ.get(
                "GROQ_SEARCH_MODEL", "openai/gpt-oss-120b"
            ),
            groq_max_request_tokens=_positive_int(
                os.environ.get("GROQ_MAX_REQUEST_TOKENS", "7000")
            ),
            google_client_id=os.environ.get("GOOGLE_CLIENT_ID", ""),
            google_client_secret=os.environ.get("GOOGLE_CLIENT_SECRET", ""),
            appa_inbox_repo=os.environ.get("APPA_INBOX_REPO", ""),
            appa_inbox_token=os.environ.get("APPA_INBOX_TOKEN", ""),
            appa_inbox_folder=os.environ.get(
                "APPA_INBOX_FOLDER", "selftest/inbox"
            ),
        )

    def configuration_problems(self) -> list[str]:
        problems: list[str] = []
        if not self.app_base_url:
            problems.append("APP_BASE_URL is required.")
        elif self.app_base_url.endswith("/"):
            problems.append("APP_BASE_URL must not end with a slash.")
        if len(self.app_password) < 12:
            problems.append("APP_PASSWORD must be at least 12 characters.")
        if len(self.session_secret) < 32:
            problems.append("SESSION_SECRET must be at least 32 characters.")
        if self.app_env not in {"production", "development"}:
            problems.append("APP_ENV must be production or development.")
        return problems

    @property
    def google_configured(self) -> bool:
        return bool(
            self.cookie_encryption_key
            and self.google_client_id
            and self.google_client_secret
        )

    @property
    def save_to_vault_configured(self) -> bool:
        return bool(self.appa_inbox_repo and self.appa_inbox_token)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 7000
    return parsed if parsed > 0 else 7000
