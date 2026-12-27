from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_segmentation_status_endpoint():
    res = client.get("/api/segmentation/status")
    assert res.status_code == 200
    assert res.json()["ready"] is True