from fastapi.testclient import TestClient

from app.embeddings import HashingEmbedder
from app.main import create_app
from tests.conftest import FakeLlm, make_settings


def test_health(client):
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["kb_chunks"] > 0
    assert data["kb_faqs"] == 6
    assert data["small_llm_configured"] is True
    assert data["large_llm_configured"] is True


def test_faq_question_uses_cache_and_costs_nothing(client, small_llm, large_llm):
    resp = client.post("/chat", json={"message": "How do I reset my password?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "cache"
    assert data["cost"]["cost_usd"] == 0.0
    assert "Forgot password" in data["answer"]
    assert small_llm.calls == 0 and large_llm.calls == 0


def test_simple_question_uses_small_model(client, small_llm, large_llm):
    resp = client.post(
        "/chat", json={"message": "How long does the free trial last?"}
    )
    data = resp.json()
    assert resp.status_code == 200
    assert data["route"] in {"cache", "small"}
    if data["route"] == "small":
        assert data["model"] == "fake-small"
        assert data["cost"]["cost_usd"] > 0
        assert data["sources"]
    assert large_llm.calls == 0


def test_complex_question_uses_large_model(client, large_llm):
    msg = (
        "Why do my webhook deliveries fail with a signature error after I "
        "rotate the secret, and how do I troubleshoot the integration step by step?"
    )
    resp = client.post("/chat", json={"message": msg})
    data = resp.json()
    assert resp.status_code == 200
    assert data["route"] == "large"
    assert data["model"] == "fake-large"
    assert large_llm.calls == 1


def test_sensitive_case_creates_handoff_with_history(client):
    first = client.post("/chat", json={"message": "How do I reset my password?"})
    session_id = first.json()["session_id"]
    resp = client.post(
        "/chat",
        json={
            "message": "I need to talk to a human agent about a chargeback",
            "session_id": session_id,
        },
    )
    data = resp.json()
    assert data["route"] == "handoff"
    assert data["handoff_id"]

    handoffs = client.get("/handoffs", params={"status": "open"}).json()["handoffs"]
    assert len(handoffs) == 1
    # Full history: first Q&A plus the escalation message and bot reply.
    assert len(handoffs[0]["history"]) == 4

    resolved = client.post(
        f"/handoffs/{data['handoff_id']}/resolve",
        json={"resolution_note": "Handled by agent"},
    )
    assert resolved.json()["status"] == "resolved"
    assert client.get("/handoffs", params={"status": "open"}).json()["handoffs"] == []


def test_uncovered_question_escalates_instead_of_guessing():
    app = create_app(
        settings=make_settings(min_similarity=0.95, faq_cache_similarity=0.99),
        embedder=HashingEmbedder(),
        small_llm=FakeLlm("fake-small"),
        large_llm=FakeLlm("fake-large"),
    )
    client = TestClient(app)
    resp = client.post("/chat", json={"message": "What is the weather on Mars?"})
    data = resp.json()
    assert data["route"] == "handoff"
    assert data["handoff_id"]


def test_no_llm_configured_returns_honest_503():
    settings = make_settings()
    settings.small.provider = "none"
    settings.small.model = ""
    settings.large.provider = "none"
    settings.large.model = ""
    app = create_app(
        settings=settings,
        embedder=HashingEmbedder(),
        small_llm=None,
        large_llm=None,
    )
    # create_app rebuilds clients from settings when None is passed; both
    # tiers are provider=none, so they stay unconfigured.
    client = TestClient(app, raise_server_exceptions=False)
    msg = (
        "Why do my webhook deliveries fail with a signature error after I "
        "rotate the secret, and how do I troubleshoot the integration step by step?"
    )
    resp = client.post("/chat", json={"message": msg})
    assert resp.status_code == 503
    assert "not configured" in resp.json()["detail"]
    # FAQ cache still works with no model at all.
    ok = client.post("/chat", json={"message": "How do I reset my password?"})
    assert ok.status_code == 200
    assert ok.json()["route"] == "cache"


def test_history_and_cost_endpoints(client):
    resp = client.post("/chat", json={"message": "How do I reset my password?"})
    session_id = resp.json()["session_id"]
    history = client.get(f"/sessions/{session_id}/history").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

    cost = client.get(f"/sessions/{session_id}/cost").json()
    assert cost["messages"] == 1
    assert cost["total_cost_usd"] == 0.0
    assert cost["comparison"]["always_large_model_cost_usd"] > 0

    summary = client.get("/cost/summary").json()
    assert summary["messages"] == 1
    assert summary["by_route"]["cache"]["messages"] == 1


def test_kb_documents_endpoint(client):
    data = client.get("/kb/documents").json()
    assert any("getting-started" in d for d in data["documents"])
    assert len(data["faqs"]) == 6
