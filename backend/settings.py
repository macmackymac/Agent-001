from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class Settings:
    app_env: str
    app_base_url: str
    app_password: str = field(repr=False)
    session_secret: str = field(repr=False)
    cookie_encryption_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = field(default="", repr=False)
    groq_model: str = "openai/gpt-oss-120b"
    groq_search_model: str = "openai/gpt-oss-120b"
    groq_max_request_tokens: int = 7000
    google_client_id: str = ""
    google_client_secret: str = field(default="", repr=False)
    appa_inbox_repo: str = ""
    appa_inbox_token: str = field(default="", repr=False)
    appa_inbox_folder: str = "selftest/inbox"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_env=_env("APP_ENV", "production"),
            app_base_url=_env("APP_BASE_URL", ""),
            app_password=_env("APP_PASSWORD", ""),
            session_secret=_env("SESSION_SECRET", ""),
            cookie_encryption_key=_env("COOKIE_ENCRYPTION_KEY", ""),
            gemini_api_key=_env("GEMINI_API_KEY", ""),
            gemini_model=_env(
                "GEMINI_MODEL", "gemini-3.5-flash-lite"
            ),
            groq_api_key=_env("GROQ_API_KEY", ""),
            groq_model=_env("GROQ_MODEL", "openai/gpt-oss-120b"),
            groq_search_model=_env(
                "GROQ_SEARCH_MODEL", "openai/gpt-oss-120b"
            ),
            groq_max_request_tokens=_positive_int(
                _env("GROQ_MAX_REQUEST_TOKENS", "7000")
            ),
            google_client_id=_env("GOOGLE_CLIENT_ID", ""),
            google_client_secret=_env("GOOGLE_CLIENT_SECRET", ""),
            appa_inbox_repo=_env("APPA_INBOX_REPO", ""),
            appa_inbox_token=_env("APPA_INBOX_TOKEN", ""),
            appa_inbox_folder=_env(
                "APPA_INBOX_FOLDER", "selftest/inbox"
            ),
        )

    def configuration_problems(self) -> list[str]:
        problems: list[str] = []
        if not self.app_base_url:
            problems.append("APP_BASE_URL is required.")
        else:
            parts = urlsplit(self.app_base_url)
            if (self.app_base_url.endswith("/") or parts.scheme not in {"http", "https"}
                    or not parts.hostname or parts.username or parts.password
                    or parts.path or parts.query or parts.fragment):
                problems.append("APP_BASE_URL must contain only a scheme and host, without a trailing slash.")
        if len(self.app_password) < 12:
            problems.append("APP_PASSWORD must be at least 12 characters.")
        if len(self.session_secret) < 32:
            problems.append("SESSION_SECRET must be at least 32 characters.")
        if self.app_env not in {"production", "development"}:
            problems.append("APP_ENV must be production or development.")
        return problems

    @property
    def google_configured(self) -> bool:
        if not (self.cookie_encryption_key and self.google_client_id and self.google_client_secret):
            return False
        try:
            from cryptography.fernet import Fernet
            Fernet(self.cookie_encryption_key.encode("ascii"))
        except (ValueError, UnicodeError):
            return False
        return True

    @property
    def save_to_vault_configured(self) -> bool:
        owner, separator, repo = self.appa_inbox_repo.partition("/")
        return bool(separator and owner and repo and "/" not in repo and self.appa_inbox_token)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 7000
    return parsed if parsed > 0 else 7000

def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value
