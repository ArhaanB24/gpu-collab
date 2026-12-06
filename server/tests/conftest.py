"""Coordinator test fixtures: a fresh registry and one room per test."""

import pytest
from fastapi.testclient import TestClient

from app.main import app, registry


@pytest.fixture()
def env():
    registry.rooms.clear()
    with TestClient(app) as client:
        room = client.post("/api/rooms").json()
        yield client, room
