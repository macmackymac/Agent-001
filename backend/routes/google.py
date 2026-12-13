from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from urllib.parse import urlencode
from dataclasses import dataclass

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse

from backend.logging_utils import log_event, log_exception
from backend.security import (
    GOOGLE_COOKIE, OAUTH_COOKIE, MAX_COOKIE_BYTES, decrypt_google_cookie,
    encrypt_google_cookie, GOOGLE_COOKIE_LIFETIME_SECONDS,
    OAUTH_COOKIE_LIFETIME_SECONDS,
)
from backend.settings import Settings

router = APIRouter()
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
SCOPES = {
    "gmail": "https://www.googleapis.com/auth/gmail.readonly",
    "drive": "https://www.googleapis.com/auth/drive.file",
    "calendar": "https://www.googleapis.com/auth/calendar.readonly",
}


@dataclass(frozen=True, slots=True)
class RefreshResult:
    tokens: dict | None
    rejected: bool = False


def _cookie(response: Response, name: str, value: str, settings: Settings, max_age: int) -> None:
    if len(value.encode("utf-8")) > MAX_COOKIE_BYTES:
        raise ValueError("cookie_too_large")
    response.set_cookie(name, value, max_age=max_age, httponly=True, samesite="lax",
                        secure=settings.app_env == "production", path="/")


def _clear_cookie(response: Response, name: str, settings: Settings) -> None:
    response.delete_cookie(name, path="/", secure=settings.app_env == "production",
                            httponly=True, samesite="lax")


def _redirect(settings: Settings, result: str | None = None) -> RedirectResponse:
    suffix = f"/?google={result}" if result else "/"
    return RedirectResponse(settings.app_base_url + suffix, status_code=302, headers={"Cache-Control": "no-store"})


def _signed_in(request: Request) -> bool:
    from backend.security import SESSION_COOKIE, verify_session_cookie
    settings = request.app.state.settings
    return verify_session_cookie(settings, request.cookies.get(SESSION_COOKIE))


def _transport(request: Request):
    factory = getattr(request.app.state, "google_http_transport_factory", None)
    return factory() if factory else None


def _redirect_uri(settings: Settings) -> str:
    return settings.app_base_url + "/api/google/callback"


@router.get("/api/google/connect")
async def google_connect(request: Request):
    settings: Settings = request.app.state.settings
    if not _signed_in(request):
        return _redirect(settings)
    if not settings.google_configured:
        return _redirect(settings, "failed")
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    oauth_data = {"state": state, "verifier": verifier,
                  "expires_at": int(time.time()) + OAUTH_COOKIE_LIFETIME_SECONDS}
    try:
        encrypted = encrypt_google_cookie(settings, oauth_data)
    except (ValueError, UnicodeError):
        return _redirect(settings, "failed")
    params = {
        "client_id": settings.google_client_id,
        "redirect_uri": _redirect_uri(settings),
        "response_type": "code",
        "scope": " ".join(SCOPES.values()),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    response = RedirectResponse(GOOGLE_AUTH_URL + "?" + urlencode(params), status_code=302)
    _cookie(response, OAUTH_COOKIE, encrypted, settings, OAUTH_COOKIE_LIFETIME_SECONDS)
    return response


async def exchange_code(request: Request, code: str, verifier: str) -> dict | None:
    settings: Settings = request.app.state.settings
    data = {"code": code, "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret, "redirect_uri": _redirect_uri(settings),
            "grant_type": "authorization_code", "code_verifier": verifier}
    try:
        async with asyncio.timeout(10):
            async with httpx.AsyncClient(transport=_transport(request), timeout=10, trust_env=False) as client:
                response = await client.post(GOOGLE_TOKEN_URL, data=data)
        if response.status_code < 200 or response.status_code >= 300:
            return None
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("access_token"), str):
            return None
        expires_in = payload.get("expires_in")
        if type(expires_in) not in (int, float) or expires_in <= 0:
            return None
        granted = payload.get("scope", "")
        scopes = granted.split() if isinstance(granted, str) else []
        return {"access_token": payload["access_token"],
                "refresh_token": payload.get("refresh_token", ""),
                "expires_at": int(time.time() + expires_in), "scopes": scopes}
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, json.JSONDecodeError) as exc:
        log_exception(logging.getLogger("backend.google"), exc, request_id="r_google",
                      event="provider_exception", level=logging.WARNING, provider="google",
                      model="oauth", error_code="token_exchange")
        return None


@router.get("/api/google/callback")
async def google_callback(request: Request):
    settings: Settings = request.app.state.settings
    response = _redirect(settings, "failed")
    _clear_cookie(response, OAUTH_COOKIE, settings)
    if not _signed_in(request):
        return _redirect(settings)
    if not settings.google_configured:
        return response
    oauth_data = decrypt_google_cookie(settings, request.cookies.get(OAUTH_COOKIE))
    supplied_state = request.query_params.get("state", "")
    expiry = oauth_data.get("expires_at") if oauth_data else None
    if (not oauth_data or not isinstance(oauth_data.get("state"), str)
            or type(expiry) is not int or expiry <= int(time.time())
            or not hmac.compare_digest(oauth_data["state"].encode("utf-8", "surrogatepass"),
                                       supplied_state.encode("utf-8", "surrogatepass"))):
        return response
    if request.query_params.get("error") == "access_denied":
        cancelled = _redirect(settings, "cancelled")
        _clear_cookie(cancelled, OAUTH_COOKIE, settings)
        return cancelled
    code = request.query_params.get("code")
    verifier = oauth_data.get("verifier")
    if not code or not isinstance(verifier, str):
        return response
    tokens = await exchange_code(request, code, verifier)
    if not tokens:
        return response
    try:
        encrypted = encrypt_google_cookie(settings, tokens)
    except (ValueError, UnicodeError):
        log_event(logging.getLogger("backend.google"), "provider_failure", provider="google",
                  model="oauth", error_code="cookie_too_large")
        return response
    connected = _redirect(settings, "connected")
    _clear_cookie(connected, OAUTH_COOKIE, settings)
    _cookie(connected, GOOGLE_COOKIE, encrypted, settings, GOOGLE_COOKIE_LIFETIME_SECONDS)
    return connected


async def refresh_tokens(request: Request, tokens: dict) -> RefreshResult:
    settings: Settings = request.app.state.settings
    refresh_token = tokens.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        return RefreshResult(None)
    data = {"client_id": settings.google_client_id, "client_secret": settings.google_client_secret,
            "refresh_token": refresh_token, "grant_type": "refresh_token"}
    try:
        async with asyncio.timeout(10):
            async with httpx.AsyncClient(transport=_transport(request), timeout=10, trust_env=False) as client:
                response = await client.post(GOOGLE_TOKEN_URL, data=data)
        if response.status_code < 200 or response.status_code >= 300:
            try:
                error_payload = response.json()
            except (ValueError, TypeError):
                error_payload = None
            rejected = (isinstance(error_payload, dict)
                        and error_payload.get("error") == "invalid_grant")
            return RefreshResult(None, rejected=rejected)
        payload = response.json()
        if not isinstance(payload, dict):
            return RefreshResult(None)
        access_token, expires_in = payload.get("access_token"), payload.get("expires_in")
        if not isinstance(access_token, str) or type(expires_in) not in (int, float) or expires_in <= 0:
            return RefreshResult(None)
        return RefreshResult({"access_token": access_token, "refresh_token": refresh_token,
                              "expires_at": int(time.time() + expires_in), "scopes": tokens.get("scopes", [])})
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, json.JSONDecodeError):
        return RefreshResult(None)


@router.post("/api/google/disconnect")
async def google_disconnect(request: Request, response: Response):
    settings: Settings = request.app.state.settings
    tokens = decrypt_google_cookie(settings, request.cookies.get(GOOGLE_COOKIE)) if settings.google_configured else None
    if tokens:
        token = tokens.get("refresh_token") or tokens.get("access_token")
        if isinstance(token, str) and token:
            try:
                async with httpx.AsyncClient(transport=_transport(request), timeout=5, trust_env=False) as client:
                    await client.post(GOOGLE_REVOKE_URL, data={"token": token})
            except httpx.HTTPError as exc:
                log_exception(logging.getLogger("backend.google"), exc, request_id=request.state.request_id,
                              event="provider_exception", level=logging.WARNING, provider="google",
                              model="revoke", error_code="revoke_failed")
    _clear_cookie(response, GOOGLE_COOKIE, settings)
    _clear_cookie(response, OAUTH_COOKIE, settings)
    return {"ok": True}


def google_connected_from_cookie(settings: Settings, value: str | None) -> bool:
    return bool(settings.google_configured and decrypt_google_cookie(settings, value))
