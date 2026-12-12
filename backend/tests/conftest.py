import ipaddress
import socket

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import Settings


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection

    def is_loopback(address):
        if not isinstance(address, tuple) or not address:
            return False
        host = address[0]
        if str(host).lower() == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def guarded_connect(sock, address):
        if is_loopback(address):
            return original_connect(sock, address)
        raise AssertionError("Tests must not use a real network connection.")

    def guarded_connect_ex(sock, address):
        if is_loopback(address):
            return original_connect_ex(sock, address)
        raise AssertionError("Tests must not use a real network connection.")

    def guarded_create_connection(address, *args, **kwargs):
        if is_loopback(address):
            return original_create_connection(address, *args, **kwargs)
        raise AssertionError("Tests must not use a real network connection.")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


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
