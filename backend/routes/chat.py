from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, available_timezones

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.agent.loop import AgentDependencies, AgentMetrics, run_agent
from backend.agent.personas import get_persona
from backend.errors import AppError, error_payload
from backend.logging_utils import log_exception
from backend.settings import Settings
from backend.security import GOOGLE_COOKIE, decrypt_google_cookie, encrypt_google_cookie
from backend.routes.google import refresh_tokens, GOOGLE_COOKIE_LIFETIME_SECONDS

router = APIRouter()
STREAM_KEEPALIVE_SECONDS = 10.0
JSON_QUESTION_LIMIT_SECONDS = 100.0


def _valid_utf8(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Text contains invalid Unicode.") from exc
    return value


class SourceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=300)
    url: str = Field(min_length=1, max_length=2000)
    read: bool | None = None

    @field_validator("title", "url")
    @classmethod
    def source_text_is_valid(cls, value: str) -> str:
        return _valid_utf8(value)

    @field_validator("url")
    @classmethod
    def source_url_is_http(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            raise ValueError("Source URL must use HTTP or HTTPS.")
        return value


class HistoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(max_length=60_000)
    sources: list[SourceInput] | None = Field(default=None, max_length=10)

    @field_validator("content")
    @classmethod
    def content_is_valid(cls, value: str) -> str:
        return _valid_utf8(value)

    @model_validator(mode="after")
    def sources_only_on_assistant(self):
        if self.sources is not None and self.role != "assistant":
            raise ValueError("Sources are allowed only on assistant history items.")
        return self


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=8000)
    history: list[HistoryInput] = Field(default_factory=list, max_length=40)
    persona: str = "personal-research-analyst"
    timezone: str = "UTC"

    @field_validator("message")
    @classmethod
    def message_is_valid(cls, value: str) -> str:
        _valid_utf8(value)
        if not value.strip():
            raise ValueError("Message must not be blank.")
        return value

    @field_validator("timezone")
    @classmethod
    def timezone_is_valid(cls, value: str) -> str:
        _valid_utf8(value)
        if value not in available_timezones():
            raise ValueError("Timezone must be an IANA timezone.")
        return value

    @field_validator("persona")
    @classmethod
    def persona_is_valid_utf8(cls, value: str) -> str:
        return _valid_utf8(value)


def _event_bytes(event: str, data: dict[str, Any]) -> bytes:
    serialized = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return f"event: {event}\ndata: {serialized}\n\n".encode("utf-8")


class ChatResponse(Response):
    media_type = "text/event-stream"

    def __init__(self, *, payload: ChatInput, settings: Settings, dependencies: AgentDependencies,
                 request_id: str, started_at: float, streamed: bool, metrics: AgentMetrics,
                 google_tokens: dict[str, Any] | None = None,
                 google_cookie_value: str | None = None, clear_google_cookie: bool = False) -> None:
        super().__init__(content=b"", status_code=200, media_type=None)
        self.payload = payload
        self.settings = settings
        self.dependencies = dependencies
        self.request_id = request_id
        self.started_at = started_at
        self.streamed = streamed
        self.metrics = metrics
        self.google_tokens = google_tokens
        self.google_cookie_value = google_cookie_value
        self.clear_google_cookie = clear_google_cookie

    async def __call__(self, scope, receive, send) -> None:
        if not self.streamed:
            await self._send_json(scope, receive, send)
        else:
            await self._send_stream(scope, receive, send)

    async def _run(self, emit=None):
        persona = get_persona(self.payload.persona)
        if persona is None:
            raise AppError(400, "invalid_request", "The selected persona is not available.")
        history = [{"role": item.role, "content": item.content} for item in self.payload.history]
        assistant_sources = [source.url for item in self.payload.history if item.role == "assistant"
                             for source in (item.sources or [])]
        return await run_agent(
            settings=self.settings,
            message=self.payload.message,
            history=history,
            persona=persona,
            timezone=self.payload.timezone,
            request_id=self.request_id,
            dependencies=self.dependencies,
            started_at=self.started_at,
            streamed=self.streamed,
            emit=emit,
            metrics=self.metrics,
            assistant_sources=assistant_sources,
            google_tokens=self.google_tokens,
        )

    def _google_cookie_headers(self) -> list[tuple[bytes, bytes]]:
        response = Response()
        if self.clear_google_cookie:
            response.delete_cookie(GOOGLE_COOKIE, path="/", secure=self.settings.app_env == "production",
                                   httponly=True, samesite="lax")
        elif self.google_cookie_value:
            response.set_cookie(GOOGLE_COOKIE, self.google_cookie_value,
                                max_age=GOOGLE_COOKIE_LIFETIME_SECONDS, httponly=True,
                                samesite="lax", secure=self.settings.app_env == "production", path="/")
        return [(b"set-cookie", value) for name, value in response.raw_headers if name.lower() == b"set-cookie"]

    async def _watch_disconnect(self, receive, disconnected: asyncio.Event) -> None:
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                disconnected.set()
                return

    async def _send_json(self, scope, receive, send) -> None:
        disconnected = asyncio.Event()
        worker = asyncio.create_task(self._run())
        watcher = asyncio.create_task(self._watch_disconnect(receive, disconnected))
        try:
            timeout = max(0.0, JSON_QUESTION_LIMIT_SECONDS - (self.dependencies.clock() - self.started_at))
            done, _ = await asyncio.wait(
                {worker, watcher}, timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if watcher in done and disconnected.is_set():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
                return
            if watcher in done and not watcher.cancelled():
                watch_error = watcher.exception()
                if watch_error is not None:
                    log_exception(logging.getLogger("backend.chat"), watch_error,
                                  request_id=self.request_id, event="exception", route="/api/chat",
                                  status=500, error_code="receive_failed")
                    time_left = max(0.0, JSON_QUESTION_LIMIT_SECONDS
                                    - (self.dependencies.clock() - self.started_at))
                    try:
                        await asyncio.wait_for(worker, timeout=time_left)
                        done.add(worker)
                    except TimeoutError:
                        worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)
            if worker not in done:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
                status = 503
                body = error_payload("llm_unavailable", "The AI services are busy. Try again in a minute.", self.request_id)
            else:
                try:
                    body = worker.result()
                    status = 200
                except AppError as exc:
                    body = error_payload(exc.code, exc.message, self.request_id)
                    status = exc.status_code
                except Exception as exc:
                    log_exception(logging.getLogger("backend.chat"), exc, request_id=self.request_id,
                                  event="exception", route="/api/chat", status=500)
                    body = error_payload("internal", "Something went wrong.", self.request_id)
                    status = 500
            encoded = json.dumps(body, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            await send({"type": "http.response.start", "status": status,
                        "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                    (b"content-length", str(len(encoded)).encode("ascii")),
                                    *self._google_cookie_headers()]})
            await send({"type": "http.response.body", "body": encoded, "more_body": False})
        finally:
            for task in (worker, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(worker, watcher, return_exceptions=True)

    async def _send_stream(self, scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream; charset=utf-8"),
                                (b"x-accel-buffering", b"no"),
                                (b"cache-control", b"no-store"),
                                *self._google_cookie_headers()]})
        await send({"type": "http.response.body", "body": _event_bytes("status", {"text": "Thinking"}),
                    "more_body": True})
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        disconnected = asyncio.Event()

        async def emit(event: str, data: dict[str, Any]) -> None:
            await queue.put((event, data))

        async def produce() -> None:
            try:
                answer = await self._run(emit)
                await emit("answer", answer)
            except AppError as exc:
                await emit("error", error_payload(exc.code, exc.message, self.request_id))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log_exception(logging.getLogger("backend.chat"), exc, request_id=self.request_id,
                              event="exception", route="/api/chat", status=500)
                await emit("error", error_payload("internal", "Something went wrong.", self.request_id))
            finally:
                await queue.put(("done", {}))

        worker = asyncio.create_task(produce())
        watcher = asyncio.create_task(self._watch_disconnect(receive, disconnected))
        try:
            while True:
                item_task = asyncio.create_task(queue.get())
                disconnect_task = asyncio.create_task(disconnected.wait())
                done, pending = await asyncio.wait(
                    {item_task, disconnect_task},
                    timeout=STREAM_KEEPALIVE_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if disconnect_task in done and disconnected.is_set():
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    return
                if item_task not in done:
                    await send({"type": "http.response.body", "body": b": keep-alive\n\n", "more_body": True})
                    continue
                event, data = item_task.result()
                await send({"type": "http.response.body", "body": _event_bytes(event, data), "more_body": event != "done"})
                if event == "done":
                    return
        finally:
            for task in (worker, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(worker, watcher, return_exceptions=True)


@router.post("/api/chat")
async def chat(payload: ChatInput, request: Request):
    settings: Settings = request.app.state.settings
    if not settings.gemini_api_key and not settings.groq_api_key:
        raise AppError(503, "not_configured", "No AI service is configured.")
    if get_persona(payload.persona) is None:
        raise AppError(400, "invalid_request", "The selected persona is not available.")
    dependencies: AgentDependencies = request.app.state.agent_dependencies
    google_tokens = None
    google_cookie_value = None
    clear_google_cookie = False
    if settings.google_configured:
        raw_google_cookie = request.cookies.get(GOOGLE_COOKIE)
        if raw_google_cookie:
            google_tokens = decrypt_google_cookie(settings, raw_google_cookie)
            if google_tokens is None:
                clear_google_cookie = True
            elif (not isinstance(google_tokens.get("expires_at"), (int, float))
                  or google_tokens["expires_at"] <= time.time() + 300):
                refresh_result = await refresh_tokens(request, google_tokens)
                if refresh_result.tokens is None:
                    google_tokens = None
                    clear_google_cookie = refresh_result.rejected
                else:
                    refreshed = refresh_result.tokens
                    google_tokens = refreshed
                    try:
                        google_cookie_value = encrypt_google_cookie(settings, refreshed)
                    except ValueError:
                        google_tokens = None
                        clear_google_cookie = True
    metrics = AgentMetrics()
    request.state.agent_metrics = metrics
    request_id = getattr(request.state, "request_id", "r_unknown")
    started_at = getattr(request.state, "request_started_at", dependencies.clock())
    streamed = "application/json" not in request.headers.get("accept", "")
    return ChatResponse(payload=payload, settings=settings, dependencies=dependencies,
                        request_id=request_id, started_at=started_at,
                        streamed=streamed, metrics=metrics, google_tokens=google_tokens,
                        google_cookie_value=google_cookie_value, clear_google_cookie=clear_google_cookie)
