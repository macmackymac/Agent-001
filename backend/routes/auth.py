from __future__ import annotations

import asyncio
import hashlib
import hmac

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict

from backend.security import (
    GOOGLE_COOKIE,
    OAUTH_COOKIE,
    SESSION_COOKIE,
    SESSION_LIFETIME_SECONDS,
    create_session_cookie,
    verify_session_cookie,
)
from backend.settings import Settings
from backend.routes.google import google_connected_from_cookie

router = APIRouter()
WRONG_PASSWORD_DELAY_SECONDS = 0.8


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str


@router.post("/api/login")
async def login(payload: LoginRequest, request: Request, response: Response):
    settings: Settings = request.app.state.settings
    password_digest = hashlib.sha256(
        payload.password.encode("utf-8", "surrogatepass")
    ).digest()
    expected_digest = hashlib.sha256(
        settings.app_password.encode("utf-8", "surrogatepass")
    ).digest()
    if not hmac.compare_digest(password_digest, expected_digest):
        await asyncio.sleep(WRONG_PASSWORD_DELAY_SECONDS)
        from backend.errors import AppError

        raise AppError(401, "wrong_password", "The password is incorrect.")

    value = create_session_cookie(settings)
    response.set_cookie(
        SESSION_COOKIE,
        value,
        max_age=SESSION_LIFETIME_SECONDS,
        httponly=True,
        samesite="lax",
        secure=settings.app_env == "production",
        path="/",
    )
    return {"ok": True}


@router.post("/api/logout")
async def logout(request: Request, response: Response):
    settings: Settings = request.app.state.settings
    for cookie_name in (SESSION_COOKIE, GOOGLE_COOKIE, OAUTH_COOKIE):
        response.delete_cookie(
            cookie_name,
            path="/",
            secure=settings.app_env == "production",
            httponly=True,
            samesite="lax",
        )
    return {"ok": True}


@router.get("/api/session")
async def session(request: Request) -> dict[str, bool]:
    settings: Settings = request.app.state.settings
    signed_in = verify_session_cookie(
        settings, request.cookies.get(SESSION_COOKIE)
    )
    google_connected = google_connected_from_cookie(settings, request.cookies.get(GOOGLE_COOKIE))
    return {"signed_in": signed_in, "google_connected": signed_in and google_connected}
