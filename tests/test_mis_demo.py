"""Demo clinic page: proxies texts to the scoring API without exposing the key or storing anything."""
import pytest
import requests
from fastapi.testclient import TestClient

from demo.mis import app as mis


class Reply:
    def __init__(self, status_code, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


@pytest.fixture
def client():
    return TestClient(mis.app)


def test_page_does_not_contain_the_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "demo-test-key")
    page = client.get("/")
    assert page.status_code == 200 and "Жалобы и анамнез" in page.text
    assert "demo-test-key" not in page.text


def test_score_is_forwarded_without_consent(client, monkeypatch):
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, json=json, headers=headers)
        return Reply(200, {"disorder_probability": 0.9})

    monkeypatch.setenv("API_KEY", "demo-test-key")
    monkeypatch.setattr(mis.requests, "post", post)
    r = client.post("/api/score", json={"text": "I feel sad"})
    assert r.json() == {"disorder_probability": 0.9}
    assert sent["url"].endswith("/predict") and sent["headers"]["X-API-Key"] == "demo-test-key"
    assert sent["json"] == {"text": "I feel sad", "consent_to_store": False}


@pytest.mark.parametrize("api_status,expected", [(422, 422), (401, 502), (500, 502)])
def test_api_errors(client, monkeypatch, api_status, expected):
    monkeypatch.setattr(mis.requests, "post", lambda *a, **k: Reply(api_status))
    assert client.post("/api/score", json={"text": "some text"}).status_code == expected


def test_api_unreachable(client, monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError
    monkeypatch.setattr(mis.requests, "post", down)
    assert client.post("/api/score", json={"text": "some text"}).status_code == 502
