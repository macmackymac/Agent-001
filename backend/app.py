from __future__ import annotations

import secrets
import string
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Match

from backend.errors import AppError, error_payload
from backend.routes.auth import router as auth_router
from backend.routes.meta import router as meta_router
from backend.settings import Settings

PUBLIC_SESSION_PATHS = {
    "/api/health",
    "/api/session",
    "/api/login",
    "/api/logout",
}
MAX_REQUEST_BYTES = 256 * 1024


def _request_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    suffix = "".join(secrets.choice(alphabet) for _ in range(6))
    return f"r_{suffix}"


def _json_error(
    request: Request, status_code: int, code: str, message: str
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "r_unknown")
    return JSONResponse(
        status_code=status_code,
        content=error_payload(code, message, request_id),
        headers={
            "Cache-Control": "no-store",
            "X-Request-Id": request_id,
        },
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.state.settings = settings or Settings.from_env()
    app.include_router(meta_router)
    app.include_router(auth_router)

    @app.middleware("http")
    async def request_guard(request: Request, call_next: Callable):
        request.state.request_id = _request_id()

        # Distinguish an unknown path or unsupported method before configuration.
        full_match = False
        for route in app.router.routes:
            match, _ = route.matches(request.scope)
            full_match |= match is Match.FULL
        if not full_match:
            return _json_error(
                request, 404, "not_found", "That route was not found."
            )

        if request.url.path != "/api/health":
            problems = app.state.settings.configuration_problems()
            if problems:
                return _json_error(
                    request,
                    503,
                    "not_configured",
                    "The application is not configured.",
                )

        if request.method == "POST":
            origin = request.headers.get("origin")
            allowed_origins = {app.state.settings.app_base_url}
            if app.state.settings.app_env == "development":
                allowed_origins.add("http://localhost:5173")
            if origin not in allowed_origins:
                return _json_error(
                    request,
                    403,
                    "bad_origin",
                    "This request came from an unapproved origin.",
                )

        if request.url.path not in PUBLIC_SESSION_PATHS:
            from backend.security import SESSION_COOKIE, verify_session_cookie

            if not verify_session_cookie(
                app.state.settings, request.cookies.get(SESSION_COOKIE)
            ):
                return _json_error(
                    request,
                    401,
                    "not_signed_in",
                    "Please sign in to continue.",
                )

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                too_large = int(content_length) > MAX_REQUEST_BYTES
            except ValueError:
                too_large = False
            if too_large:
                return _json_error(
                    request, 413, "too_large", "The request body is too large."
                )
        body = await request.body()
        if len(body) > MAX_REQUEST_BYTES:
            return _json_error(
                request, 413, "too_large", "The request body is too large."
            )

        try:
            response = await call_next(request)
        except Exception:
            # Avoid Starlette's default traceback logging, which could include
            # secrets or user content from an unexpected exception.
            response = _json_error(
                request, 500, "internal", "Something went wrong."
            )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        return _json_error(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_error_handler(
        request: Request, exc: StarletteHTTPException
    ):
        mapping = {
            400: (400, "invalid_request", "The request is invalid."),
            404: (404, "not_found", "That route was not found."),
            405: (404, "not_found", "That route was not found."),
            413: (413, "too_large", "The request body is too large."),
        }
        status_code, code, message = mapping.get(
            exc.status_code,
            (500, "internal", "Something went wrong."),
        )
        return _json_error(request, status_code, code, message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ):
        return _json_error(
            request,
            400,
            "invalid_request",
            "The request is missing a field or contains an invalid field.",
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        return _json_error(
            request, 500, "internal", "Something went wrong."
        )

    @app.middleware("http")
    async def response_headers(request: Request, call_next: Callable):
        response: Response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-Id"] = getattr(
            request.state, "request_id", "r_unknown"
        )
        return response

    return app


app = create_app()
