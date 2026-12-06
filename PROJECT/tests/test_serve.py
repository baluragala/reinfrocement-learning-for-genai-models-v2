import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from rlgenai.config import load_config  # noqa: E402
from rlgenai.serve import create_app  # noqa: E402


def test_chat_endpoint_with_fake_generator():
    calls = []

    def fake(msgs, max_new):
        calls.append((msgs, max_new))
        return ["- Open Settings\n- Click Billing"]

    client = TestClient(create_app(load_config(None, use_env=False), generator=fake))
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/v1/chat", json={"message": "Where is my invoice?", "max_new_tokens": 50})
    assert r.status_code == 200
    assert r.json()["reply"].startswith("- Open")
    assert calls == [(["Where is my invoice?"], 50)]
    assert client.post("/v1/chat", json={"message": ""}).status_code == 422
