from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_p5_readme_covers_setup_settings_limits_layout_and_operating_rules():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for required in (
        "## Local setup", "uv sync", "uv run uvicorn backend.app:app --reload",
        "uv run pytest backend/tests -v", "## Settings", "## API and operating limits",
        "## Repository layout", "no server-side lockout counter", "parallel guesses are not slowed",
        "One device cannot be signed out remotely", "5,500 English characters",
        "6,960 English characters", "1,988 Japanese characters", "40 searches a day",
        "Testing mode", "disconnect the new chatbot first", "Do not merge them into `feature/ollama-primary-provider`",
        "L5(a) fake-rate-limit flow", "165-second Groq gate",
        "Streamlit Community Cloud checks `uv.lock` before `requirements.txt`",
        "no UI, database", "fake LLM, web, Google and GitHub responses",
    ):
        assert required in readme


def test_env_example_lists_names_only_and_contains_every_setting():
    names = (ROOT / "env.example").read_text(encoding="utf-8").splitlines()
    expected = {
        "APP_ENV", "APP_BASE_URL", "APP_PASSWORD", "SESSION_SECRET", "COOKIE_ENCRYPTION_KEY",
        "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL", "GROQ_SEARCH_MODEL",
        "GROQ_MAX_REQUEST_TOKENS", "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET",
        "APPA_INBOX_REPO", "APPA_INBOX_TOKEN", "APPA_INBOX_FOLDER",
    }
    assert set(names) == expected
    assert all("=" not in line and line for line in names)
