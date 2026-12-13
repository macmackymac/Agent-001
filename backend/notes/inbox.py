from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from backend.errors import AppError
from backend.logging_utils import log_exception, log_event
from backend.settings import Settings

GITHUB_API = "https://api.github.com"
GITHUB_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "appa-chatbot",
}
NOTE_ID_RE = re.compile(r"^\d{8}-\d{6}-[a-z0-9]{6}$", re.ASCII)


@dataclass(slots=True)
class InboxDependencies:
    transport_factory: object = None
    sleep: object = asyncio.sleep


def validate_note_id(note_id: str) -> bool:
    if not isinstance(note_id, str) or NOTE_ID_RE.fullmatch(note_id) is None:
        return False
    try:
        datetime.strptime(note_id[:15], "%Y%m%d-%H%M%S")
        return True
    except ValueError:
        return False


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def plugin_escape_size(content: str) -> int:
    size = len(content.encode("utf-8"))
    size += 3 * (content.count("<") + content.count(">"))
    size += content.count("`")
    size += 2 * (content.count("[[") + content.count("%%"))
    size += content.count("![")
    size += sum(1 for line in content.splitlines() if line.startswith("~~~"))
    return size


def _one_line(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def build_note_file(note_id: str, title: str, body: str, sources: list[dict]) -> str:
    created = datetime.strptime(note_id[:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    lines = ["---", f"appa_id: {_json_string(note_id)}", f"title: {_json_string(title)}",
             f"created: {_json_string(created.strftime('%Y-%m-%dT%H:%M:%SZ'))}", "---",
             "From: APPA Chatbot", "", body]
    if sources:
        lines.extend(["", "Sources:"])
        for source in sources:
            safe_title = _one_line(source["title"])
            lines.append(f"- {safe_title}: {source['url']}")
    return "\n".join(lines) + "\n"


def trim_full_body_to_fit(note_id: str, title: str, body: str, sources: list[dict], *, max_bytes=18_000) -> tuple[str, bool]:
    body = body.replace("\r\n", "\n")
    if plugin_escape_size(build_note_file(note_id, title, body, sources)) < max_bytes:
        return body, False
    paragraphs = body.split("\n\n")
    marker = "[Shortened to fit]"
    kept: list[str] = []
    for paragraph in paragraphs:
        candidate = "\n\n".join([*kept, paragraph, marker]) if paragraph else "\n\n".join([*kept, marker])
        if plugin_escape_size(build_note_file(note_id, title, candidate, sources)) >= max_bytes:
            break
        kept.append(paragraph)
    shortened = "\n\n".join([*kept, marker])
    while plugin_escape_size(build_note_file(note_id, title, shortened, sources)) >= max_bytes and kept:
        kept.pop()
        shortened = "\n\n".join([*kept, marker])
    return shortened, True


def _path(folder: str, name: str) -> str:
    return f"{folder.strip('/')}/{name}" if folder.strip("/") else name


def _parent_folders(folder: str) -> tuple[str, str]:
    parent = folder.strip("/").rsplit("/", 1)[0] if "/" in folder.strip("/") else ""
    return _path(parent, "done"), _path(parent, "processing")


def _contents_path(repo: str, path: str) -> str:
    owner, name = repo.split("/", 1)
    encoded = quote(path, safe="/")
    return f"{GITHUB_API}/repos/{owner}/{name}/contents/{encoded}"


def _decode_file(data: dict) -> bytes | None:
    if not isinstance(data, dict) or not isinstance(data.get("content"), str):
        return None
    try:
        return base64.b64decode(data["content"].encode("ascii"), validate=False)
    except (ValueError, UnicodeError):
        return None


class InboxClient:
    def __init__(self, settings: Settings, request_id: str, dependencies: InboxDependencies):
        self.settings = settings
        self.request_id = request_id
        self.dependencies = dependencies
        self.logger = logging.getLogger("backend.notes.inbox")
        self.headers = {**GITHUB_HEADERS, "Authorization": f"Bearer {settings.appa_inbox_token}"}

    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        factory = self.dependencies.transport_factory
        transport = factory() if factory else None
        async with asyncio.timeout(10):
            async with httpx.AsyncClient(transport=transport, timeout=10, trust_env=False) as client:
                return await client.request(method, _contents_path(self.settings.appa_inbox_repo, path),
                                            headers=self.headers, **kwargs)

    async def _file_at(self, path: str) -> tuple[int, bytes | None]:
        try:
            response = await self._request("GET", path)
        except (httpx.HTTPError, TimeoutError) as exc:
            log_exception(self.logger, exc, request_id=self.request_id, event="provider_exception",
                          level=logging.WARNING, provider="github", model="contents",
                          error_code="connection")
            raise AppError(502, "inbox_unavailable", "The note inbox is unavailable.") from None
        if response.status_code == 404:
            return 404, None
        if response.status_code in {401, 403}:
            raise AppError(502, "inbox_access", "The note inbox could not be accessed.")
        if response.status_code < 200 or response.status_code >= 300:
            raise AppError(502, "inbox_unavailable", "The note inbox is unavailable.")
        try:
            data = response.json()
        except ValueError:
            return response.status_code, None
        return response.status_code, _decode_file(data)

    async def moved_file(self, note_id: str) -> tuple[bool, bytes | None]:
        done_folder, processing_folder = _parent_folders(self.settings.appa_inbox_folder)
        status, content = await self._file_at(_path(done_folder, f"{note_id}.md"))
        if status not in {200, 404}:
            return False, None
        if status == 200:
            return True, content
        try:
            response = await self._request("GET", processing_folder)
        except (httpx.HTTPError, TimeoutError) as exc:
            log_exception(self.logger, exc, request_id=self.request_id, event="provider_exception",
                          level=logging.WARNING, provider="github", model="contents",
                          error_code="connection")
            raise AppError(502, "inbox_unavailable", "The note inbox is unavailable.") from None
        if response.status_code == 404:
            return False, None
        if response.status_code in {401, 403}:
            raise AppError(502, "inbox_access", "The note inbox could not be accessed.")
        if response.status_code < 200 or response.status_code >= 300:
            raise AppError(502, "inbox_unavailable", "The note inbox is unavailable.")
        try:
            children = response.json()
        except ValueError:
            return False, None
        if not isinstance(children, list):
            return False, None
        for child in children:
            if not isinstance(child, dict) or child.get("type") != "dir" or not isinstance(child.get("path"), str):
                continue
            file_path = _path(child["path"], f"{note_id}.md")
            status, content = await self._file_at(file_path)
            if status == 200:
                return True, content
            if status in {401, 403}:
                raise AppError(502, "inbox_access", "The note inbox could not be accessed.")
        return False, None

    async def _existing_inbox_file(self, path: str, desired: bytes) -> bool:
        status, existing = await self._file_at(path)
        if status in {401, 403}:
            raise AppError(502, "inbox_access", "The note inbox could not be accessed.")
        return status == 200 and existing == desired

    async def save(self, note_id: str, title: str, content: str) -> None:
        desired = content.encode("utf-8")
        moved, found = await self.moved_file(note_id)
        if moved:
            if found == desired:
                return
            raise AppError(409, "note_conflict", "A different note with this ID has already been saved.")
        path = _path(self.settings.appa_inbox_folder, f"{note_id}.md")
        body = {"message": f"Chatbot note {note_id}",
                "content": base64.b64encode(desired).decode("ascii")}
        delays = (0.5, 1.0)
        attempt = 0
        moved_retry_used = False
        while attempt < 3:
            attempt += 1
            try:
                response = await self._request("PUT", path, json=body)
            except (httpx.TimeoutException, TimeoutError, httpx.ConnectError) as exc:
                log_exception(self.logger, exc, request_id=self.request_id, event="provider_exception",
                              level=logging.WARNING, provider="github", model="contents",
                              error_code="timeout" if isinstance(exc, (httpx.TimeoutException, TimeoutError)) else "connection")
                if attempt == 3:
                    break
                await self.dependencies.sleep(delays[attempt - 1])
                continue
            except httpx.HTTPError as exc:
                log_exception(self.logger, exc, request_id=self.request_id, event="provider_exception",
                              level=logging.WARNING, provider="github", model="contents", error_code="connection")
                if attempt == 3:
                    break
                await self.dependencies.sleep(delays[attempt - 1])
                continue
            status = response.status_code
            if status in {200, 201}:
                return
            if status in {401, 403, 404}:
                raise AppError(502, "inbox_access", "The note inbox could not be accessed.")
            if status == 422:
                try:
                    error_message = response.json().get("message", "")
                except (ValueError, AttributeError):
                    error_message = ""
                if "sha" not in str(error_message).lower():
                    break
                if await self._existing_inbox_file(path, desired):
                    return
                status_existing, _ = await self._file_at(path)
                if status_existing == 404 and not moved_retry_used:
                    moved, found = await self.moved_file(note_id)
                    if moved:
                        if found == desired:
                            return
                        raise AppError(409, "note_conflict", "A different note with this ID has already been saved.")
                    moved_retry_used = True
                    continue
                raise AppError(409, "note_conflict", "A different note with this ID has already been saved.")
            if status in {409, 429} or status >= 500:
                if attempt == 3:
                    break
                await self.dependencies.sleep(delays[attempt - 1])
                continue
            break
        log_event(self.logger, "provider_failure", request_id=self.request_id,
                  provider="github", model="contents", status=502, error_code="inbox_unavailable")
        raise AppError(502, "inbox_unavailable", "The note inbox is unavailable.")
