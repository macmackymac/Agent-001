from __future__ import annotations

import hashlib
import hmac
import re
import time

from fastapi import Request

from backend.errors import AppError
from backend.settings import Settings

SESSION_COOKIE = "appa_session"
GOOGLE_COOKIE = "appa_google"
OAUTH_COOKIE = "appa_oauth"
SESSION_LIFETIME_SECONDS = 30 * 24 * 60 * 60
MAX_COOKIE_BYTES = 3800


def _session_key(settings: Settings) -> bytes:
    return hmac.new(
        settings.session_secret.encode("utf-8"),
        settings.app_password.encode("utf-8"),
        hashlib.sha256,
    ).digest()


def create_session_cookie(settings: Settings, *, now_ms: int | None = None) -> str:
    expiry = (now_ms if now_ms is not None else int(time.time() * 1000)) + (
        SESSION_LIFETIME_SECONDS * 1000
    )
    expiry_text = str(expiry)
    signature = hmac.new(
        _session_key(settings), expiry_text.encode("ascii"), hashlib.sha256
    ).hexdigest()
    value = f"{expiry_text}.{signature}"
    if len(value.encode("utf-8")) > MAX_COOKIE_BYTES:
        raise ValueError("Session cookie exceeds the cookie size limit.")
    return value


def verify_session_cookie(
    settings: Settings, value: str | None, *, now_ms: int | None = None
) -> bool:
    if not value:
        return False
    try:
        encoded_value = value.encode("utf-8", "surrogatepass")
        if len(encoded_value) > MAX_COOKIE_BYTES:
            return False
        expiry_text, supplied_signature = value.split(".", 1)
        if not expiry_text.isascii() or not expiry_text.isdigit():
            return False
        if re.fullmatch(r"[0-9a-f]{64}", supplied_signature) is None:
            return False
        expiry = int(expiry_text)
        current_time = now_ms if now_ms is not None else int(time.time() * 1000)
        if expiry <= current_time:
            return False
        expected = hmac.new(
            _session_key(settings), expiry_text.encode("ascii"), hashlib.sha256
        ).digest()
        supplied = bytes.fromhex(supplied_signature)
        return hmac.compare_digest(expected, supplied)
    except (ValueError, UnicodeError):
        return False


async def require_session(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if not verify_session_cookie(
        settings, request.cookies.get(SESSION_COOKIE)
    ):
        raise AppError(401, "not_signed_in", "Please sign in to continue.")
