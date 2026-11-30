# FRAUD RISK AGENT  (Step 2 of 5, runs in parallel with Policy Retrieval)
# Uses an LLM: no. It is a classic XGBoost model trained by scripts/train_fraud_model.py.
# What it does: gives the claim a fraud risk score from 0 to 1 and a tier (low / medium / high).
# How: looks up the policyholder's history, builds features, and runs the saved model.
# Output: FraudRiskResult. Unknown policy numbers are treated as new customers.
# Next: Adjudication uses the tier: high escalates, only low can be auto-approved.

import logging
from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline

from src.artifacts import load_claims, load_model
from src.config import config
from src.schemas import ExtractedClaim, FeatureContribution, FraudRiskResult

logger = logging.getLogger(__name__)

TOP_FEATURES = 3
MODEL_VERSION = "fraud_classifier_v2"

_DROP_COLS = ["PolicyNumber", "FraudFound_P"]


def lookup_policyholder_profile(policy_number: str) -> dict[str, Any]:
    """
    Looks up a policyholder's historical feature profile from the raw claims dataset.

    Drops identification and target columns to return exactly the feature set
    expected by the fraud classification model.
    """
    df = load_claims()

    if policy_number not in df.index:
        logger.info("Policy number '%s' not found. Treating as a new policyholder.", policy_number)
        return {}

    row = df.loc[policy_number].drop(labels=_DROP_COLS, errors="ignore")
    return row.to_dict()  # type: ignore


def _top_contributions(model: Pipeline, profile: dict[str, Any]) -> list[FeatureContribution]:
    features = model.named_steps["features"]
    booster = model.named_steps["classifier"].get_booster()
    matrix = xgb.DMatrix(features.transform(pd.DataFrame([profile])))
    contribs = booster.predict(matrix, pred_contribs=True)[0][:-1]

    totals: dict[str, float] = {}
    for name, contrib in zip(features.get_feature_names_out(), contribs):
        stripped = name.split("__", 1)[1]
        column = next(c for c in profile if stripped == c or stripped.startswith(f"{c}_"))
        totals[column] = totals.get(column, 0.0) + float(contrib)

    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:TOP_FEATURES]
    return [
        FeatureContribution(
            feature_name=column,
            value=value if isinstance(value := profile[column], str) else float(value),
            contribution=total,
        )
        for column, total in ranked
    ]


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
        top_contributing_features=_top_contributions(model, profile),
        model_version=MODEL_VERSION,
    )
