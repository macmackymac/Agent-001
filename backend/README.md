# APPA Chatbot v2 backend

This is the Python 3.13 FastAPI backend for Macky’s single-user research chatbot. It serves the `/api/*` routes used by the separate website; it has no UI, database, or saved chat history. The application keeps no user credentials or chat state between requests. Google credentials are carried only in encrypted, HTTP-only cookies, and note drafts are saved to a private GitHub inbox only after the user confirms.

## Local setup

From the repository root, install the locked project environment and run the API:

```powershell
uv sync
uv run uvicorn backend.app:app --reload
```

Set the environment variables below in the process environment before starting the server. Use `APP_ENV=development` for local work. The app listens on the Uvicorn default address and port. The frontend is not part of this repository’s backend work.

Run the offline test suite from the repository root:

```powershell
uv run pytest backend/tests -v
```

Tests use fake LLM, web, Google and GitHub responses. They do not need API keys and must not contact live services. `backend/env.example` lists the variable names without values.

## Settings

The backend reads settings from environment variables only. Required application settings lock every API route except `/api/health` when missing or too short. Optional integrations stay unavailable until their own settings are present.

| Variable | Purpose | Default or requirement |
|---|---|---|
| `APP_ENV` | Cookie security and development origin rules | `production`; set `development` locally |
| `APP_BASE_URL` | Website origin and Google callback base | Required; scheme and host only, with no path, query, fragment or trailing slash |
| `APP_PASSWORD` | The single-user login password | Required; at least 12 characters |
| `SESSION_SECRET` | Signs login sessions | Required; at least 32 characters |
| `COOKIE_ENCRYPTION_KEY` | Fernet encryption for Google cookies | Required for Google; must be a valid Fernet key |
| `GEMINI_API_KEY` | Main chat and summary provider | Optional; chat needs at least one LLM key |
| `GEMINI_MODEL` | Gemini model | `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Backup chat provider and web search | Optional; chat needs at least one LLM key |
| `GROQ_MODEL` | Backup model | `openai/gpt-oss-120b` |
| `GROQ_SEARCH_MODEL` | Model used by Groq browser search | `openai/gpt-oss-120b` |
| `GROQ_MAX_REQUEST_TOKENS` | Maximum size for a Groq answer request, including completion reserve | `7000` |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID | Required for Google |
| `GOOGLE_CLIENT_SECRET` | Google OAuth client secret | Required for Google |
| `APPA_INBOX_REPO` | Private GitHub inbox repository as `owner/name` | Required for saving notes |
| `APPA_INBOX_TOKEN` | Token restricted to that private repository | Required for saving notes |
| `APPA_INBOX_FOLDER` | Inbox directory in the repository | `selftest/inbox`; set `inbox` for live use |

Generate a Fernet key locally when configuring Google:

```powershell
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Do not put real values in source files, test fixtures, logs, or commits. Use fake values in tests. The `/api/options` feature flags report whether settings are present; they do not test whether an external service is working.

## API and operating limits

- Login uses an HTTP-only, `SameSite=Lax` session cookie that expires after 30 days. Production cookies are `Secure`. Changing either `APP_PASSWORD` or `SESSION_SECRET` invalidates every device’s session.
- There is no server-side lockout counter. Failed logins wait 800 ms, and a long password is the protection against guessing. The delay applies to each failed request independently; parallel guesses are not slowed by a shared counter. One device cannot be signed out remotely. Logging out clears cookies on the device making that request.
- Requests are limited to 256 KB. The API returns safe JSON errors with a request ID and `Cache-Control: no-store`. It does not enable CORS or the FastAPI documentation routes.
- Chat uses Gemini first and Groq as a fixed fallback for that question. Groq requests include at most 1,200 completion tokens within the configured request budget. Search and answers share Groq’s 8,000-token-per-minute free limit; expect at most about 40 searches a day if Groq does no answering, fewer when Groq also answers. Groq may change or end free access to browser search.
- With the longest persona and all tool schemas, the rough remaining room is about 5,500 English characters across the question, history and page results; Japanese text uses substantially more tokens per character. In the L3 fixture with a full history and three long pages, the measured largest whole question was 6,960 English characters and 1,988 Japanese characters after history trimming and tool omission; each final request was 5,800 input tokens plus the 1,200-token completion reserve. Actual room depends on the conversation and tool results.
- A streamed question has a 240-second limit. Search is offered only when at least 110 seconds remain on Gemini or 165 seconds on Groq. Up to two searches and four page reads are permitted per question. A Groq 429 is waited on only when a readable `retry-after` fits the request’s remaining-time rules; no wait is guessed. Plain JSON answers do not wait on tool calls.
- The L5(a) fake-rate-limit flow with the current longest persona is not verified end to end: it can search, but the following page-offering call cannot meet the 165-second Groq gate. The gate stays in place; the persona text is planned to be shortened before rerunning this case.
- Page reading accepts only URLs supplied by the user or search, checks public IP addresses and pins the checked address through redirects. It accepts HTML, XHTML and plain text, reads at most 2 MB after decompression, and returns at most 12,000 extracted characters.
- Google requests use `gmail.readonly`, `calendar.readonly`, and `drive.file` only as granted. The app is in Google’s Testing mode, so Google may expire its authorization after seven days. The Google cookie is cleared after a rejected refresh, and the user can reconnect.
- The new and old chatbots share a Google Cloud project and may not both be connected at once. To use Google in the old Streamlit chatbot, disconnect the new chatbot first, then connect the old one again. The old chatbot’s Google access should work again after the new chatbot is disconnected.
- Note files are checked against the Obsidian plugin’s post-escape size budget and are created in the configured private GitHub inbox without a `sha`, so the backend never overwrites an existing note. The plugin may move notes from `inbox/` into `processing/` and then `done/`; retries compare those copies before creating another file.

## Repository layout

```text
backend/
  app.py                 FastAPI application and request guard
  settings.py            Environment-backed settings
  errors.py              Safe API error contract
  security.py            Login sessions and encrypted Google cookies
  routes/                Auth, chat, Google, notes and metadata routes
  agent/                 Personas, prompts, request budget and agent loop
  llm/                   Gemini/Groq chain and provider handling
  tools/                 Basic tools, web search, page reader and Google tools
  notes/                 Plugin-compatible note format and GitHub inbox client
  env.example            Setting names only, without values
  tests/                 Offline contract and regression tests
  tests/samples/          Byte-for-byte expected note file
personas/                Existing persona prompts, loaded from the repository root
pyproject.toml           Python packages and Vercel entry point
uv.lock                  Locked project dependencies
.python-version          Python 3.13
```

The three root project files `pyproject.toml`, `uv.lock`, and `.python-version` belong to this backend branch. Do not merge them into `feature/ollama-primary-provider` or another branch used by the old Streamlit app. Streamlit Community Cloud checks `uv.lock` before `requirements.txt` in the same directory, so merging the backend package files there could change the old app’s environment. The existing Streamlit application and its `requirements.txt` remain separate and unchanged.
