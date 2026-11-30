import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.agents.fraud_risk import MODEL_VERSION
from src.config import config

ROOT = Path(__file__).parent.parent


def main():
    df = pd.read_csv(ROOT / "data" / "raw" / "claims.csv").drop(columns=["PolicyNumber"])
    y = df.pop("FraudFound_P")
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )

    categorical = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
    model = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
                    remainder="passthrough",
                ),
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=463,
                    max_depth=3,
                    learning_rate=0.063,
                    subsample=0.806,
                    colsample_bytree=0.716,
                    min_child_weight=3,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]
    thresholds = config.thresholds
    tiers = pd.cut(
        scores,
        [0, thresholds.fraud_auto_approve_ceiling, thresholds.fraud_auto_escalate, 1],
        labels=["low", "medium", "high"],
        right=False,
    )
    tier_table = (
        pd.DataFrame({"tier": tiers, "fraud": y_test.to_numpy()})
        .groupby("tier", observed=False)["fraud"]
        .agg(claims="count", fraud_rate="mean")
    )

    metrics = {
        "model_version": MODEL_VERSION,
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "tiers": tier_table.reset_index().to_dict("records"),
    }
    print(json.dumps(metrics, indent=2, default=str))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "fraud_classifier.joblib")
    (ROOT / "models" / "fraud_classifier_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
