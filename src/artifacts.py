from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import config

_BASE_POLICY_PREFIX = {
    "Liability": "LIAB",
    "Collision": "COLL",
    "All Perils": "ALLP",
}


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
def load_claims() -> pd.DataFrame:
    csv_path = Path(config.paths.raw_claims_dataset)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Claims dataset not found at: {csv_path.resolve()}")

    df = pd.read_csv(csv_path, dtype={"PolicyNumber": str})
    df["_policy_key"] = _synthetic_policy_numbers(df)
    return df.drop_duplicates("_policy_key").set_index("_policy_key")
