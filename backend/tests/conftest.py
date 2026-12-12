import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        app_env="development",
        app_base_url="https://appa.example.test",
        app_password="made-up-test-password",
        session_secret="made-up-test-session-secret-long-enough",
    )


@pytest.fixture
def app_factory():
    return create_app


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))
