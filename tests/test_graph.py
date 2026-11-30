import pytest
from langgraph.types import Command

from src import graph
from src.schemas import (
    AdjudicationDecision,
    ClaimSubmission,
    DecisionStatus,
    EscalationQueue,
    EscalationReason,
    ExtractedClaim,
    FraudRiskResult,
    PipelineState,
    PolicyRetrievalResult,
)


def _claim(confidence: float = 0.95) -> ExtractedClaim:
    return ExtractedClaim(submission_id="s1", extraction_confidence=confidence)


def _fraud() -> FraudRiskResult:
    return FraudRiskResult(
        submission_id="s1", risk_score=0.9, risk_tier="high", model_version="t"
    )


def _policy() -> PolicyRetrievalResult:
    return PolicyRetrievalResult(
        submission_id="s1",
        policy_number="P1",
        is_covered=True,
        retrieval_confidence=0.9,
    )


def _decision(status: DecisionStatus, reasons: list[EscalationReason]):
    return AdjudicationDecision(
        submission_id="s1", status=status, reasoning="r", escalation_reasons=reasons
    )


def _run() -> dict:
    submission = ClaimSubmission(submission_id="s1", raw_text="x")
    return graph.build_pipeline().invoke(
        PipelineState(submission=submission), graph.thread_config("s1")
    )


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(graph, "extract_claim", lambda s: _claim())
    monkeypatch.setattr(graph, "score_fraud_risk", lambda c: _fraud())
    monkeypatch.setattr(graph, "retrieve_policy", lambda c: _policy())
    monkeypatch.setattr(
        graph,
        "adjudicate",
        lambda c, p, f: _decision(DecisionStatus.APPROVED, []),
    )
    return monkeypatch


def test_approved_claim_has_no_escalation_packet(patched):
    result = _run()
    assert result["decision"].status == DecisionStatus.APPROVED
    assert result.get("escalation_packet") is None
    assert result["errors"] == []


def test_high_fraud_escalation_goes_to_fraud_queue(patched):
    patched.setattr(
        graph,
        "adjudicate",
        lambda c, p, f: _decision(
            DecisionStatus.ESCALATED, [EscalationReason.HIGH_FRAUD_RISK]
        ),
    )
    packet = _run()["escalation_packet"]
    assert packet.queue == EscalationQueue.FRAUD_REVIEW
    assert packet.policy_result is not None


def test_other_escalation_goes_to_adjudicator_queue(patched):
    patched.setattr(
        graph,
        "adjudicate",
        lambda c, p, f: _decision(
            DecisionStatus.ESCALATED, [EscalationReason.HIGH_CLAIM_VALUE]
        ),
    )
    assert _run()["escalation_packet"].queue == EscalationQueue.ADJUDICATOR


def test_low_extraction_confidence_skips_fraud_and_policy(patched):
    patched.setattr(graph, "extract_claim", lambda s: _claim(0.1))

    def boom(c):
        raise AssertionError("should not run")

    patched.setattr(graph, "score_fraud_risk", boom)
    patched.setattr(graph, "retrieve_policy", boom)
    result = _run()
    assert result["errors"] == []
    assert result.get("fraud_result") is None
    assert result.get("policy_result") is None
    assert result["decision"].escalation_reasons == [
        EscalationReason.LOW_CONFIDENCE_EXTRACTION
    ]
    assert result["escalation_packet"] is not None


def test_intake_error_escalates_with_errors(patched):
    def boom(s):
        raise RuntimeError("bad json")

    patched.setattr(graph, "extract_claim", boom)
    result = _run()
    assert result["errors"] == ["intake: bad json"]
    assert result["decision"].status == DecisionStatus.ESCALATED
    assert result["decision"].escalation_reasons == [EscalationReason.PROCESSING_ERROR]
    assert "bad json" in result["decision"].reasoning
    assert result["escalation_packet"].queue == EscalationQueue.ADJUDICATOR


def test_fraud_error_escalates_after_parallel_branches(patched):
    def boom(c):
        raise RuntimeError("model missing")

    patched.setattr(graph, "score_fraud_risk", boom)
    result = _run()
    assert result["errors"] == ["fraud_risk: model missing"]
    assert result["policy_result"] is not None
    assert result["decision"].status == DecisionStatus.ESCALATED
    assert result["escalation_packet"] is not None


def test_adjudication_error_escalates(patched):
    def boom(c, p, f):
        raise RuntimeError("llm down")

    patched.setattr(graph, "adjudicate", boom)
    result = _run()
    assert result["errors"] == ["adjudication: llm down"]
    assert result["decision"].status == DecisionStatus.ESCALATED
    assert result["escalation_packet"] is not None


def test_missing_input_is_recorded_not_raised(patched, caplog):
    patched.setattr(graph, "score_fraud_risk", lambda c: None)
    patched.setattr(graph, "retrieve_policy", lambda c: None)
    result = _run()
    assert result["errors"] == ["adjudication: missing policy_result"]
    assert result["decision"].status == DecisionStatus.ESCALATED
    assert result["escalation_packet"] is not None
    assert "adjudication failed for submission s1" in caplog.text


def test_logs_record_each_step_in_order(patched):
    logs = _run()["logs"]
    names = [line.split(":")[0] for line in logs]
    assert names[0] == "intake"
    assert set(names[1:3]) == {"fraud_risk", "policy_retrieval"}
    assert names[3] == "adjudication"
    assert all("ok (" in line for line in logs)


def test_logs_record_failure_with_message(patched):
    def boom(s):
        raise RuntimeError("bad json")

    patched.setattr(graph, "extract_claim", boom)
    logs = _run()["logs"]
    assert logs[0].startswith("intake: failed after")
    assert "bad json" in logs[0]
    assert any(line.startswith("early_escalation: ok") for line in logs)


def _missing(fields: list[str]):
    return lambda s: ExtractedClaim(
        submission_id="s1", extraction_confidence=0.3, missing_fields=fields
    )


def test_missing_required_fields_pauses_with_questions(patched):
    patched.setattr(graph, "extract_claim", _missing(["incident_date", "claimed_amount"]))
    result = _run()
    assert len(result["clarification_questions"]) == 2
    assert result["__interrupt__"]
    assert result.get("decision") is None


def test_answer_loops_back_to_intake_and_completes(patched):
    calls = []

    def extract(s):
        calls.append(s.raw_text)
        if "Additional information" in s.raw_text:
            return _claim()
        return ExtractedClaim(
            submission_id="s1", extraction_confidence=0.3, missing_fields=["incident_date"]
        )

    patched.setattr(graph, "extract_claim", extract)
    pipeline = graph.build_pipeline()
    cfg = graph.thread_config("s1")
    submission = ClaimSubmission(submission_id="s1", raw_text="x")
    pipeline.invoke(PipelineState(submission=submission), cfg)
    result = pipeline.invoke(Command(resume="it was 2026-02-10"), cfg)
    assert len(calls) == 2
    assert "it was 2026-02-10" in calls[1]
    assert result["submission"].submission_id == "s1"
    assert result["clarification_rounds"] == 1
    assert result["clarification_questions"] == []
    assert result["decision"].status == DecisionStatus.APPROVED


def test_still_missing_after_max_rounds_escalates(patched):
    patched.setattr(graph, "extract_claim", _missing(["incident_date"]))
    pipeline = graph.build_pipeline()
    cfg = graph.thread_config("s1")
    submission = ClaimSubmission(submission_id="s1", raw_text="x")
    result = pipeline.invoke(PipelineState(submission=submission), cfg)
    for _ in range(graph.config.thresholds.max_clarification_rounds):
        assert result.get("__interrupt__")
        result = pipeline.invoke(Command(resume="unknown"), cfg)
    assert not result.get("__interrupt__")
    assert result["decision"].escalation_reasons == [
        EscalationReason.LOW_CONFIDENCE_EXTRACTION
    ]


def test_custom_llm_reaches_parallel_nodes_and_is_cleared(patched):
    from src.schemas import CustomLLM

    seen = {}

    def spy(name, result):
        def fn(c):
            seen[name] = graph._request_llm.get()
            return result

        return fn

    patched.setattr(graph, "score_fraud_risk", spy("fraud", _fraud()))
    patched.setattr(graph, "retrieve_policy", spy("policy", _policy()))
    custom = CustomLLM(provider="groq", model="m", api_key="sk-x")
    with graph.custom_llm_for(custom):
        _run()
    assert seen["fraud"] is custom and seen["policy"] is custom
    assert graph._request_llm.get() is None
