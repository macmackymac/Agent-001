from __future__ import annotations

import logging
import secrets
import string
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Match

from backend.errors import AppError, error_payload
from backend.agent.loop import AgentDependencies, AgentMetrics
from backend.llm.chain import LLMChain
from backend.logging_utils import configure_logging, log_event, log_exception
from backend.routes.chat import router as chat_router
from backend.routes.auth import router as auth_router
from backend.routes.meta import router as meta_router
from backend.routes.google import router as google_router
from backend.routes.notes import router as notes_router
from backend.settings import Settings

PUBLIC_SESSION_PATHS = {"/api/health", "/api/session", "/api/login", "/api/logout",
                        "/api/google/connect", "/api/google/callback"}
MAX_REQUEST_BYTES = 256 * 1024


def _request_id() -> str:
    return "r_" + "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(6))


def _error_response(status: int, code: str, message: str, request_id: str) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_payload(code, message, request_id),
                        headers={"Cache-Control": "no-store", "X-Request-Id": request_id})


def _iter_concrete_routes(routes):
    """Unwrap FastAPI's included-router containers to their path-bearing routes."""
    for route in routes:
        path = getattr(route, "path", None)
        if isinstance(path, str):
            yield route
            continue
        original_router = getattr(route, "original_router", None)
        if original_router is not None:
            yield from _iter_concrete_routes(original_router.routes)


class RequestGuardMiddleware:
    """Pure ASGI request ordering, bounded body buffering, and safe response logging."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.logger = logging.getLogger("backend.request")

    async def __call__(self, scope: dict[str, Any], receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = _request_id()
        request_state = scope.setdefault("state", {})
        request_state["request_id"] = request_id
        scope_app = scope.get("app")
        request_clock = getattr(getattr(scope_app, "state", None), "request_clock", time.monotonic)
        request_state["request_started_at"] = request_clock()
        started = time.perf_counter()
        path = scope.get("path", "")
        route = "unmatched"
        status_code = 500
        request_logged = False

        def log_request_end() -> None:
            nonlocal request_logged
            if request_logged:
                return
            request_logged = True
            metrics = scope.get("state", {}).get("agent_metrics")
            log_event(self.logger, "request_complete", request_id=request_id, route=route,
                      status=status_code, duration_ms=round((time.perf_counter() - started) * 1000),
                      provider=getattr(metrics, "provider", None),
                      model=getattr(metrics, "model", None),
                      tool_names=getattr(metrics, "tool_names", None) or [],
                      steps=getattr(metrics, "steps", 0))

        async def emit_error(status: int, code: str, message: str) -> None:
            nonlocal status_code
            status_code = status
            response = _error_response(status, code, message, request_id)
            await response(scope, receive, tracked_send)

        response_started = False
        response_finished = False

        async def tracked_send(message):
            nonlocal response_started, response_finished, status_code
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers = [(key, value) for key, value in headers
                           if key.lower() not in {b"cache-control", b"x-request-id"}]
                headers.extend([(b"cache-control", b"no-store"),
                                (b"x-request-id", request_id.encode("ascii"))])
                message = {**message, "headers": headers}
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                response_finished = True
                log_request_end()

        try:
            # Resolve route and method before checking configuration or reading input.
            matched_route = None
            for registered in _iter_concrete_routes(scope["app"].router.routes):
                match, _ = registered.matches(scope)
                if match is Match.FULL:
                    matched_route = registered.path
                    break
            if matched_route is None:
                await emit_error(404, "not_found", "That route was not found.")
                return
            route = matched_route

            settings: Settings = scope["app"].state.settings
            if path != "/api/health" and settings.configuration_problems():
                await emit_error(503, "not_configured", "The application is not configured.")
                return

            raw_headers = scope.get("headers", [])
            headers = {key.decode("latin1").lower(): value.decode("latin1")
                       for key, value in raw_headers}
            cookie_headers = [value.decode("latin1") for key, value in raw_headers
                              if key.lower() == b"cookie"]
            if cookie_headers:
                headers["cookie"] = "; ".join(cookie_headers)
            if scope.get("method") == "POST":
                allowed = {settings.app_base_url}
                if settings.app_env == "development":
                    allowed.add("http://localhost:5173")
                if headers.get("origin") not in allowed:
                    await emit_error(403, "bad_origin", "This request came from an unapproved origin.")
                    return

            if path not in PUBLIC_SESSION_PATHS:
                from backend.security import SESSION_COOKIE, verify_session_cookie
                cookie_header = headers.get("cookie", "")
                cookies = {}
                for pair in cookie_header.split(";"):
                    key, sep, value = pair.strip().partition("=")
                    if sep:
                        cookies[key] = value
                if not verify_session_cookie(settings, cookies.get(SESSION_COOKIE)):
                    await emit_error(401, "not_signed_in", "Please sign in to continue.")
                    return

            try:
                declared = int(headers.get("content-length", "0"))
            except ValueError:
                declared = 0
            if declared > MAX_REQUEST_BYTES:
                await emit_error(413, "too_large", "The request body is too large.")
                return

            body_events = []
            body_size = 0
            while True:
                event = await receive()
                body_events.append(event)
                if event["type"] == "http.disconnect":
                    break
                if event["type"] == "http.request":
                    body_size += len(event.get("body", b""))
                    if body_size > MAX_REQUEST_BYTES:
                        await emit_error(413, "too_large", "The request body is too large.")
                        return
                    if not event.get("more_body", False):
                        break

            replay = deque(body_events)

            async def replay_receive():
                if replay:
                    return replay.popleft()
                return await receive()

            await self.app(scope, replay_receive, tracked_send)
        except Exception as exc:
            log_exception(self.logger, exc, request_id=request_id,
                          event="exception", level=logging.ERROR, route=route, status=status_code)
            if not response_started:
                await emit_error(500, "internal", "Something went wrong.")
            # Once streaming began, stop safely without propagating the failure.
        finally:
            log_request_end()


def create_app(settings: Settings | None = None) -> FastAPI:
    configure_logging()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None,
                  telemetry={"tracing": False, "metrics": False, "logs": False})
    app.state.settings = settings or Settings.from_env()
    app.state.request_clock = time.monotonic
    app.state.agent_dependencies = AgentDependencies(
        chain_factory=lambda: LLMChain(app.state.settings),
        clock=lambda: app.state.request_clock(),
        wall_clock=lambda: datetime.now(timezone.utc),
    )
    app.include_router(meta_router)
    app.include_router(auth_router)
    app.include_router(google_router)
    app.include_router(notes_router)
    app.include_router(chat_router)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        return _error_response(exc.status_code, exc.code, exc.message,
                               getattr(request.state, "request_id", "r_unknown"))

    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_error_handler(request: Request, exc: StarletteHTTPException):
        mapping = {
            400: (400, "invalid_request", "The request is invalid."),
            404: (404, "not_found", "That route was not found."),
            405: (404, "not_found", "That route was not found."),
            413: (413, "too_large", "The request body is too large."),
        }
        status, code, message = mapping.get(exc.status_code, (500, "internal", "Something went wrong."))
        return _error_response(status, code, message, getattr(request.state, "request_id", "r_unknown"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return _error_response(400, "invalid_request",
                               "The request is missing a field or contains an invalid field.",
                               getattr(request.state, "request_id", "r_unknown"))

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        return _error_response(500, "internal", "Something went wrong.",
                               getattr(request.state, "request_id", "r_unknown"))

    app.add_middleware(RequestGuardMiddleware)
    return app


app = create_app()
