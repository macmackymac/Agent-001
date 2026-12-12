import asyncio
import io
import logging

from fastapi import Request
from fastapi.responses import StreamingResponse

from backend.app import create_app
from backend.security import SESSION_COOKIE, create_session_cookie
from backend.logging_utils import PrivacyFormatter


def _scope(app, path="/api/probe", method="POST", headers=()):
    return {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "headers": list(headers),
        "server": ("test", 80), "client": ("test", 1234),
        "app": app,
    }


def _headers(settings, cookie=True, extra=()):
    result = [(b"origin", b"https://appa.example.test")]
    if cookie:
        result.append((b"cookie", f"{SESSION_COOKIE}={create_session_cookie(settings)}".encode()))
    result.extend(extra)
    return result


def _runner(app, scope, events, *, send_hook=None):
    async def run():
        sent = []

        async def receive():
            if events:
                return events.pop(0)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if send_hook:
                send_hook(message)

        await app(scope, receive, send)
        return sent

    return asyncio.run(run())


def test_unauthenticated_large_request_returns_401_without_reading_body(settings):
    app = create_app(settings)
    app.add_api_route("/api/probe", lambda: {"ok": True}, methods=["POST"])
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * 300_000, "more_body": False}

    sent = []

    async def run():
        async def send(message):
            sent.append(message)
        await app(_scope(app, headers=_headers(settings, cookie=False)), receive, send)

    asyncio.run(run())
    assert reads == 0
    assert sent[0]["status"] == 401


def test_buffered_body_replays_then_disconnect_reaches_route(settings):
    app = create_app(settings)
    observed = {}

    async def route(request: Request):
        observed["body"] = await request.body()
        observed["disconnect"] = await request.receive()
        return {"ok": True}

    app.add_api_route("/api/probe", route, methods=["POST"])
    events = [
        {"type": "http.request", "body": b"payload", "more_body": False},
        {"type": "http.disconnect"},
    ]
    sent = _runner(app, _scope(app, headers=_headers(settings)), events)
    assert observed == {"body": b"payload", "disconnect": {"type": "http.disconnect"}}
    assert sent[0]["status"] == 200


def test_error_after_response_start_is_safely_logged_and_not_rethrown(settings):
    app = create_app(settings)

    async def route():
        async def stream():
            yield b"visible-prefix"
            raise RuntimeError("private user answer and key")
        return StreamingResponse(stream())

    app.add_api_route("/api/probe", route, methods=["POST"])
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(PrivacyFormatter())
    logger = logging.getLogger("backend.request")
    logger.addHandler(handler)
    try:
        sent = _runner(app, _scope(app, headers=_headers(settings)), [])
    finally:
        logger.removeHandler(handler)
    body = b"".join(item.get("body", b"") for item in sent if item["type"] == "http.response.body")
    printed = output.getvalue()
    assert body == b"visible-prefix"
    assert "private user answer and key" not in printed
    assert "RuntimeError" in printed
    assert "request_complete" in printed
    assert sent[0]["status"] == 200


def test_request_log_is_emitted_after_final_response_chunk(settings):
    app = create_app(settings)
    app.add_api_route("/api/probe", lambda: {"ok": True}, methods=["POST"])
    order = []
    logger = logging.getLogger("backend.request")

    class OrderedHandler(logging.Handler):
        def emit(self, record):
            order.append("log")

    handler = OrderedHandler()
    logger.addHandler(handler)
    try:
        def observe(message):
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                order.append("last_chunk")
        _runner(app, _scope(app, headers=_headers(settings)), [], send_hook=observe)
    finally:
        logger.removeHandler(handler)
    assert order.index("last_chunk") < order.index("log")
