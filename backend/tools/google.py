from __future__ import annotations

import asyncio
import io
import json
import logging
from typing import Any

from backend.logging_utils import log_exception
from backend.tools.basic import TOOL_ERROR, ToolOutcome
from backend.tools.context import ToolContext

SCOPE_FOR_TOOL = {
    "read_recent_emails": "https://www.googleapis.com/auth/gmail.readonly",
    "get_calendar_events": "https://www.googleapis.com/auth/calendar.readonly",
    "save_to_google_drive": "https://www.googleapis.com/auth/drive.file",
}


def _client(api: str, context: ToolContext):
    tokens = context.google_tokens or {}
    if context.google_service_factory:
        return context.google_service_factory(api, tokens)
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    credentials = Credentials(
        token=tokens.get("access_token"), refresh_token=tokens.get("refresh_token"),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=context.settings.google_client_id,
        client_secret=context.settings.google_client_secret,
        scopes=tokens.get("scopes", []),
    )
    version = "v3" if api in {"drive", "calendar"} else "v1"
    return build(api, version, credentials=credentials, cache_discovery=False)


def _http_status(exc: BaseException) -> int | None:
    return getattr(getattr(exc, "resp", None), "status", None)


def _failure(name: str, context: ToolContext, exc: BaseException) -> ToolOutcome:
    status = _http_status(exc)
    log_exception(logging.getLogger("backend.tools.google"), exc, request_id=context.request_id,
                  event="provider_exception", level=logging.WARNING, provider="google",
                  model=name, status=status, error_code="google_api")
    if status in {401, 403}:
        message = "Google isn't connected."
    else:
        message = "The Google service could not complete that request."
    return ToolOutcome(f"{TOOL_ERROR} {message}", failed=True, counts_as_failure=True,
                       label="Using Google")


def _run_sync(name: str, arguments: dict[str, Any], context: ToolContext, now) -> str:
    if name == "read_recent_emails":
        service = _client("gmail", context)
        listed = service.users().messages().list(userId="me", q="is:unread",
                                                 maxResults=arguments["max_results"]).execute()
        output = []
        for item in listed.get("messages", [])[:arguments["max_results"]]:
            message = service.users().messages().get(
                userId="me", id=item["id"], format="metadata",
                metadataHeaders=["From", "Subject"],
            ).execute()
            headers = {value.get("name", "").lower(): value.get("value", "")
                       for value in message.get("payload", {}).get("headers", [])}
            output.append({"sender": headers.get("from", ""), "subject": headers.get("subject", "")})
        return json.dumps(output, ensure_ascii=False)
    if name == "get_calendar_events":
        service = _client("calendar", context)
        result = service.events().list(
            calendarId="primary", timeMin=now.isoformat().replace("+00:00", "Z"),
            maxResults=arguments["max_results"], singleEvents=True, orderBy="startTime",
        ).execute()
        events = []
        for item in result.get("items", []):
            start = item.get("start", {})
            events.append({"start": start.get("dateTime", start.get("date", "")),
                           "title": item.get("summary", "")})
        return json.dumps(events, ensure_ascii=False)
    filename, content = arguments["filename"], arguments["content"]
    if (not filename or len(filename) > 120 or "/" in filename or "\\" in filename
            or len(content.encode("utf-8")) > 200 * 1024):
        return f"{TOOL_ERROR} the filename or content is over its limit."
    from googleapiclient.http import MediaIoBaseUpload
    service = _client("drive", context)
    media = MediaIoBaseUpload(io.BytesIO(content.encode("utf-8")), mimetype="text/plain", resumable=False)
    created = service.files().create(body={"name": filename, "mimeType": "text/plain"},
                                     media_body=media, fields="id,name,mimeType").execute()
    return json.dumps({"id": created.get("id", ""), "name": created.get("name", filename)})


async def execute_google_tool(name: str, arguments: dict[str, Any], context: ToolContext,
                              now) -> ToolOutcome:
    if not context.google_tokens or SCOPE_FOR_TOOL[name] not in set(context.google_tokens.get("scopes", [])):
        return ToolOutcome(f"{TOOL_ERROR} Google isn't connected.", failed=True,
                           counts_as_failure=False, label="Using Google")
    try:
        value = await asyncio.to_thread(_run_sync, name, arguments, context, now)
    except Exception as exc:
        return _failure(name, context, exc)
    return ToolOutcome(value, failed=value.startswith(TOOL_ERROR),
                       counts_as_failure=value.startswith(TOOL_ERROR), label="Using Google")
