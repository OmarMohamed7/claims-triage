# FRAUD RISK AGENT  (Step 2 of 5, runs in parallel with Policy Retrieval)
# Uses an LLM: no. It is a classic XGBoost model trained by scripts/train_fraud_model.py.
# What it does: gives the claim a fraud risk score from 0 to 1 and a tier (low / medium / high).
# How: looks up the policyholder's history, builds features, and runs the saved model.
# Output: FraudRiskResult. Unknown policy numbers are treated as new customers.
# Next: Adjudication uses the tier: high escalates, only low can be auto-approved.

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import config
from src.schemas import ExtractedClaim, FraudRiskResult

logger = logging.getLogger(__name__)

MODEL_VERSION = "fraud_classifier_v1"

_BASE_POLICY_PREFIX = {
    "Liability": "LIAB",
    "Collision": "COLL",
    "All Perils": "ALLP",
}
_DROP_COLS = ["PolicyNumber", "FraudFound_P"]


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    model_path = Path(config.models.fraud_model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Fraud model not found at '{model_path.resolve()}' -- "
            "run scripts/train_fraud_model.py first."
        )

    return joblib.load(model_path)  # type: ignore


def _synthetic_policy_numbers(df: pd.DataFrame) -> pd.Series:
    prefix = df["BasePolicy"].map(_BASE_POLICY_PREFIX).fillna("GEN")
    return "POL-" + prefix + "-" + df["PolicyNumber"].astype(int).astype(str).str.zfill(6)


@lru_cache(maxsize=1)
def _load_claims() -> pd.DataFrame:
    csv_path = Path(config.paths.raw_claims_dataset)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Claims dataset not found at: {csv_path.resolve()}")

    df = pd.read_csv(csv_path, dtype={"PolicyNumber": str})
    df["_policy_key"] = _synthetic_policy_numbers(df)
    return df.drop_duplicates("_policy_key").set_index("_policy_key")


def lookup_policyholder_profile(policy_number: str) -> dict[str, Any]:
    """
    Looks up a policyholder's historical feature profile from the raw claims dataset.

    Drops identification and target columns to return exactly the feature set
    expected by the fraud classification model.
    """
    df = _load_claims()

    if policy_number not in df.index:
        logger.info("Policy number '%s' not found. Treating as a new policyholder.", policy_number)
        return {}

    row = df.loc[policy_number].drop(labels=_DROP_COLS, errors="ignore")
    return row.to_dict()  # type: ignore


def _risk_tier(risk_score: float) -> str:
    if risk_score < config.thresholds.fraud_auto_approve_ceiling:
        return "low"
    if risk_score >= config.thresholds.fraud_auto_escalate:
        return "high"
    return "medium"


def _unknown_result(claim: ExtractedClaim) -> FraudRiskResult:
    return FraudRiskResult(
        submission_id=claim.submission_id,
        risk_score=0,
        risk_tier="unknown",
        model_version="",
    )


def score_fraud_risk(claim: ExtractedClaim) -> FraudRiskResult:
    if not claim.policy_number:
        return _unknown_result(claim)

    profile = lookup_policyholder_profile(claim.policy_number)
    if not profile:
        return _unknown_result(claim)

    model = load_model()
    proba = model.predict_proba(pd.DataFrame([profile]))[0]  # type: ignore
    risk_score = float(proba[list(model.classes_).index(1)])

    return FraudRiskResult(
        submission_id=claim.submission_id,
        risk_score=risk_score,
        risk_tier=_risk_tier(risk_score),
        top_contributing_features=[],
        model_version=MODEL_VERSION,
    )
