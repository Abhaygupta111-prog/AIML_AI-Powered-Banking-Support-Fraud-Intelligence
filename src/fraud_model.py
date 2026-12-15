"""Transaction fraud classifier (structured data) used for risk scoring."""
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, RANDOM_SEED, TRANSACTIONS_CSV

FRAUD_MODEL_PATH = MODEL_DIR / "fraud_model.joblib"

CATEGORICAL = ["merchant_category", "transaction_type", "city"]
BINARY_FLAGS = ["velocity_flag", "geo_anomaly_flag", "high_amount_flag"]
NUMERIC = ["amount_inr", "hour_of_day"]


def _prepare(frame: pd.DataFrame, use_categorical: bool) -> pd.DataFrame:
    """Build the feature matrix; categorical columns are one-hot encoded when requested."""
    features = frame[NUMERIC].copy()
    features["is_night"] = frame["hour_of_day"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    features["log_amount"] = np.log1p(frame["amount_inr"])
    for col in BINARY_FLAGS:
        features[col] = (frame[col] == "Yes").astype(int)
    if not use_categorical:
        return features
    features["is_international"] = (frame["is_international"] == "Yes").astype(int)
    dummies = pd.get_dummies(frame[CATEGORICAL], prefix=CATEGORICAL, dtype=int)
    return pd.concat([features, dummies], axis=1)


def _fit(frame: pd.DataFrame, use_categorical: bool):
    features = _prepare(frame, use_categorical)
    x_train, x_test, y_train, y_test = train_test_split(
        features, frame["fraud_label"], test_size=0.25,
        random_state=RANDOM_SEED, stratify=frame["fraud_label"])
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", min_samples_leaf=2,
        random_state=RANDOM_SEED, n_jobs=-1).fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "report": classification_report(y_test, (proba >= 0.5).astype(int), zero_division=0),
    }
    return model, list(features.columns), metrics


def train_fraud_model() -> Dict[str, object]:
    """Train two variants and save the behavioural one for production.

    In this synthetic dataset, city, merchant_category, transaction_type and
    is_international each perfectly separate fraud from legitimate rows (e.g.
    every Dubai/London/New York row is fraud, every Credit Card row is legit).
    A model using them scores 1.000 by memorising generator rules, so the
    production model uses behavioural signals only (amount, hour, velocity,
    geo-anomaly and high-amount flags). Both variants are reported.
    """
    frame = pd.read_csv(TRANSACTIONS_CSV)
    model, columns, metrics = _fit(frame, use_categorical=False)
    _, _, leaky_metrics = _fit(frame, use_categorical=True)
    importances = pd.Series(model.feature_importances_, index=columns).sort_values(ascending=False)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "columns": columns}, FRAUD_MODEL_PATH)
    return {"metrics": metrics, "metrics_with_leak": leaky_metrics,
            "top_features": importances.head(8).round(3).to_dict()}


class FraudScorer:
    """Scores a single transaction dict with the trained model."""

    def __init__(self):
        try:
            bundle = joblib.load(FRAUD_MODEL_PATH)
        except FileNotFoundError as err:
            raise RuntimeError("Fraud model missing. Run `python train.py` first.") from err
        self.model, self.columns = bundle["model"], bundle["columns"]

    def score(self, transaction: Dict) -> float:
        """Return the fraud probability (0-1) for one transaction."""
        row = pd.DataFrame([{
            "amount_inr": 0.0, "hour_of_day": 12, "merchant_category": "Other",
            "transaction_type": "UPI", "city": "Unknown", "velocity_flag": "No",
            "geo_anomaly_flag": "No", "high_amount_flag": "No", "is_international": "No",
            **transaction}])
        features = _prepare(row, use_categorical=False).reindex(columns=self.columns, fill_value=0)
        return float(self.model.predict_proba(features)[0, 1])
