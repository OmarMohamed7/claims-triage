import csv
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable
from uuid import uuid4

import uvicorn
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi_swagger_ui_theme import setup_swagger_ui_theme
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.artifacts import load_claims, load_model
from src.config import config
from src.graph import build_pipeline, custom_llm_for, thread_config
from src.review_store import ReviewStore
from src.schemas import (
    ClaimAnswer,
    ClaimRequest,
    CustomLLM,
    ClaimSubmission,
    DecisionStatus,
    EscalationPacket,
    HumanReviewOutcome,
    PipelineState,
    ReviewDecisionRequest,
    ReviewHistoryItem,
)

logging.basicConfig(level=logging.INFO)

USAGE_LOG = "usage.csv"
CSV_HEADER = [
    "Request ID", "Datetime", "Endpoint Triggered", "Client IP Address",
    "Response Time", "Status Code", "Successful",
]


limiter = Limiter(key_func=get_remote_address)


def check_artifacts() -> None:
    missing = []
    if not Path(config.models.fraud_model_path).is_file():
        missing.append("fraud model (run: uv run python -m scripts.train_fraud_model)")
    if not Path(config.paths.qdrant_path).is_dir():
        missing.append("policy index (run: uv run python -m scripts.build_policy_index)")
    if missing:
        raise RuntimeError("Missing artifacts: " + "; ".join(missing))


def purge_old_checkpoints(pool: ConnectionPool, saver: PostgresSaver, days: int) -> None:
    with pool.connection() as conn:
        old = conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id "
            "HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %s)",
            (days,),
        ).fetchall()
    for row in old:
        saver.delete_thread(row["thread_id"])


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    check_artifacts()
    load_model()
    load_claims()
    pool = None
    checkpointer = None
    if config.paths.reviews_database_url:
        pool = ConnectionPool(
            config.paths.reviews_database_url,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
            check=ConnectionPool.check_connection,
            open=True,
        )
        checkpointer = PostgresSaver(pool)  # type: ignore[arg-type]
        checkpointer.setup()
        purge_old_checkpoints(pool, checkpointer, config.api.checkpoint_retention_days)
    app.state.pipeline = build_pipeline(checkpointer)
    app.state.reviews = ReviewStore(config.paths.reviews_db, config.paths.reviews_database_url)
    print(f"Hello from Claims Triage \nApp Version: {config.VERSION}\n")
    yield
    del app.state.pipeline
    if pool:
        pool.close()


app = FastAPI(docs_url=None, lifespan=app_lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

setup_swagger_ui_theme(app=app, docs_path="/docs")


@app.middleware("http")
async def monitor_service(
    req: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    req_id = uuid4().hex
    request_datetime = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()
    response = await call_next(req)
    response_time = round(time.perf_counter() - start_time, 4)
    response.headers["X-Response-Time"] = str(response_time)
    response.headers["X-API-Request-ID"] = req_id
    with open(USAGE_LOG, "a", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(CSV_HEADER)
        writer.writerow(
            [
                req_id,
                request_datetime,
                req.url,
                req.client.host if req.client else "",
                response_time,
                response.status_code,
                response.status_code < 400,
            ]
        )
    return response


@app.get("/health")
def health():
    return {"status": "ok", "version": config.VERSION}


@app.get("/models")
def models():
    return {
        "default": config.models.default_llm,
        "choices": config.models.llm_choices,
    }


@app.post("/claims", response_model=PipelineState)
@limiter.limit(config.api.rate_limit)
def submit_claim(request: Request, body: ClaimRequest):
    if (
        body.custom_llm is None
        and body.model is not None
        and body.model not in config.models.llm_choices
    ):
        raise HTTPException(status_code=400, detail=f"Model not allowed: {body.model}")
    submission = ClaimSubmission(
        submission_id=uuid4().hex,
        raw_text=body.raw_text,
        policy_number=body.policy_number,
    )
    return _run(
        request,
        PipelineState(submission=submission, model=body.model),
        submission.submission_id,
        body.custom_llm,
    )


@app.post("/claims/{submission_id}/answer", response_model=PipelineState)
@limiter.limit(config.api.rate_limit)
def answer_claim(request: Request, submission_id: str, body: ClaimAnswer):
    snapshot = request.app.state.pipeline.get_state(thread_config(submission_id))
    if snapshot.next != ("await_answer",):
        raise HTTPException(status_code=409, detail="No pending questions for this claim")
    return _run(request, Command(resume=body.answer), submission_id, body.custom_llm)


def _run(
    request: Request,
    payload: PipelineState | Command,
    submission_id: str,
    custom_llm: CustomLLM | None,
) -> PipelineState:
    with custom_llm_for(custom_llm):
        result = request.app.state.pipeline.invoke(payload, thread_config(submission_id))
    state = PipelineState(**result)
    if state.escalation_packet:
        request.app.state.reviews.add(state.escalation_packet)
    return state


@app.get("/reviews", response_model=list[EscalationPacket])
def list_reviews(request: Request, pending: bool = True):
    return request.app.state.reviews.list(pending_only=pending)


@app.get("/reviews/history", response_model=list[ReviewHistoryItem])
def review_history(request: Request):
    return request.app.state.reviews.history()


@app.post("/reviews/{submission_id}/decision", response_model=HumanReviewOutcome)
def decide_review(request: Request, submission_id: str, body: ReviewDecisionRequest):
    outcome = HumanReviewOutcome(
        submission_id=submission_id,
        reviewer_id=body.reviewer_id,
        final_status=DecisionStatus.APPROVED if body.approve else DecisionStatus.DENIED,
        approved_amount=body.approved_amount if body.approve else None,
        reviewer_notes=body.notes,
    )
    if not request.app.state.reviews.decide(outcome):
        raise HTTPException(status_code=404, detail="No pending review with that id")
    return outcome


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
