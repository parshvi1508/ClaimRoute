import pytest
from fastapi.testclient import TestClient

from claimroute.api.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_config(client: TestClient):
    r = client.get("/config")
    assert r.status_code == 200
    data = r.json()
    assert "chunking" in data
    assert "version" in data
