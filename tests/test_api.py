import pytest
from fastapi.testclient import TestClient

import main
from src import graph
from src.schemas import DecisionStatus, EscalationReason, ExtractedClaim
from tests.test_graph import _claim, _decision, _fraud, _policy


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main.config.paths, "reviews_db", str(tmp_path / "reviews.db"))
    monkeypatch.setattr(main.config.paths, "reviews_database_url", "")
    monkeypatch.setattr(graph, "extract_claim", lambda s: _claim())
    monkeypatch.setattr(graph, "score_fraud_risk", lambda c: _fraud())
    monkeypatch.setattr(graph, "retrieve_policy", lambda c: _policy())
    monkeypatch.setattr(
        graph, "adjudicate", lambda c, p, f: _decision(DecisionStatus.APPROVED, [])
    )
    main.limiter.reset()
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_submit_claim_returns_pipeline_state(client):
    response = client.post("/claims", json={"raw_text": "x", "policy_number": "P1"})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"]["status"] == "approved"
    assert body["errors"] == []


def test_submit_claim_requires_raw_text(client):
    assert client.post("/claims", json={}).status_code == 422


def test_rate_limit_returns_429(client):
    codes = [client.post("/claims", json={"raw_text": "x"}).status_code for _ in range(11)]
    assert codes[:10] == [200] * 10
    assert codes[10] == 429


def test_missing_artifacts_fail_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(main.config.models, "fraud_model_path", str(tmp_path / "none.joblib"))
    with pytest.raises(RuntimeError, match="fraud model"):
        with TestClient(main.app):
            pass


def test_models_endpoint_lists_default(client):
    body = client.get("/models").json()
    assert body["default"] in body["choices"]


def test_disallowed_model_is_rejected(client):
    response = client.post("/claims", json={"raw_text": "x", "model": "groq:nope"})
    assert response.status_code == 400


def test_custom_llm_is_used_and_key_is_not_echoed(client, monkeypatch):
    from src import llm

    seen = {}

    def extract(submission):
        provider = llm.get_llm()
        seen["type"] = type(provider).__name__
        seen["key"] = provider._api_key
        return _claim()

    monkeypatch.setattr(graph, "extract_claim", extract)
    response = client.post(
        "/claims",
        json={
            "raw_text": "x",
            "custom_llm": {"provider": "groq", "model": "llama-x", "api_key": "sk-test-123"},
        },
    )
    assert response.status_code == 200
    assert seen == {"type": "GroqProvider", "key": "sk-test-123"}
    assert "sk-test-123" not in response.text
    assert "custom_llm" not in response.json()


def test_custom_llm_validation(client):
    bad = {"provider": "evil", "model": "m", "api_key": "k"}
    assert client.post("/claims", json={"raw_text": "x", "custom_llm": bad}).status_code == 422


@pytest.fixture
def review_client(monkeypatch, tmp_path):
    monkeypatch.setattr(main.config.paths, "reviews_db", str(tmp_path / "reviews.db"))
    monkeypatch.setattr(main.config.paths, "reviews_database_url", "")
    monkeypatch.setattr(graph, "extract_claim", lambda s: _claim())
    monkeypatch.setattr(graph, "score_fraud_risk", lambda c: _fraud())
    monkeypatch.setattr(graph, "retrieve_policy", lambda c: _policy())
    monkeypatch.setattr(
        graph,
        "adjudicate",
        lambda c, p, f: _decision(DecisionStatus.ESCALATED, [EscalationReason.HIGH_CLAIM_VALUE]),
    )
    main.limiter.reset()
    with TestClient(main.app) as c:
        yield c


def test_escalated_claim_is_queued_and_can_be_decided(review_client):
    review_client.post("/claims", json={"raw_text": "x"})
    queue = review_client.get("/reviews").json()
    assert len(queue) == 1
    submission_id = queue[0]["submission_id"]

    response = review_client.post(
        f"/reviews/{submission_id}/decision",
        json={"approve": True, "approved_amount": 500, "notes": "ok"},
    )
    assert response.json()["final_status"] == "approved"
    assert review_client.get("/reviews").json() == []
    done = review_client.get("/reviews", params={"pending": False}).json()
    assert done[0]["status"] == "approved"


def test_decision_on_unknown_or_decided_review_is_404(review_client):
    assert review_client.post("/reviews/nope/decision", json={"approve": False}).status_code == 404
    review_client.post("/claims", json={"raw_text": "x"})
    submission_id = review_client.get("/reviews").json()[0]["submission_id"]
    assert review_client.post(f"/reviews/{submission_id}/decision", json={"approve": False}).status_code == 200
    assert review_client.post(f"/reviews/{submission_id}/decision", json={"approve": True}).status_code == 404


def test_history_lists_decided_reviews(review_client):
    review_client.post("/claims", json={"raw_text": "x"})
    submission_id = review_client.get("/reviews").json()[0]["submission_id"]
    assert review_client.get("/reviews/history").json() == []
    review_client.post(
        f"/reviews/{submission_id}/decision", json={"approve": False, "notes": "no"}
    )
    history = review_client.get("/reviews/history").json()
    assert len(history) == 1
    assert history[0]["outcome"]["final_status"] == "denied"
    assert history[0]["outcome"]["reviewer_notes"] == "no"
    assert history[0]["packet"]["submission_id"] == submission_id


def _ask_then_complete(monkeypatch):
    def extract(submission):
        if "Additional information" in submission.raw_text:
            return _claim()
        return ExtractedClaim(
            submission_id="s1", extraction_confidence=0.3, missing_fields=["incident_date"]
        )

    monkeypatch.setattr(graph, "extract_claim", extract)


def test_missing_fields_return_questions_then_answer_completes(client, monkeypatch):
    _ask_then_complete(monkeypatch)
    first = client.post("/claims", json={"raw_text": "x"}).json()
    assert first["decision"] is None
    assert len(first["clarification_questions"]) == 1
    submission_id = first["submission"]["submission_id"]

    done = client.post(f"/claims/{submission_id}/answer", json={"answer": "2026-02-10"})
    assert done.status_code == 200
    body = done.json()
    assert body["submission"]["submission_id"] == submission_id
    assert body["decision"]["status"] == "approved"
    assert body["clarification_questions"] == []

    again = client.post(f"/claims/{submission_id}/answer", json={"answer": "again"})
    assert again.status_code == 409


def test_answer_for_unknown_claim_is_rejected(client):
    assert client.post("/claims/nope/answer", json={"answer": "x"}).status_code == 409


def test_custom_key_is_never_checkpointed(client, monkeypatch):
    _ask_then_complete(monkeypatch)
    custom = {"provider": "groq", "model": "llama-x", "api_key": "sk-secret-777"}
    first = client.post("/claims", json={"raw_text": "x", "custom_llm": custom}).json()
    submission_id = first["submission"]["submission_id"]
    client.post(
        f"/claims/{submission_id}/answer", json={"answer": "2026-02-10", "custom_llm": custom}
    )
    storage = main.app.state.pipeline.checkpointer.storage
    stored = repr(storage) + repr(main.app.state.pipeline.checkpointer.blobs)
    assert "sk-secret-777" not in stored
