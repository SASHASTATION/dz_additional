"""Assemble order + Feast online features and score the Champion PyFunc."""

import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore

from training.train_optuna import CUSTOMER_FEATURE_COLS, FEATURE_COLS, ROOT
from training.promote_model import REGISTERED_MODEL_NAME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "dvc_pipeline/data/test_fraud.parquet")
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    orders = pd.read_parquet(args.input).head(args.rows).reset_index(drop=True)
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    online = store.get_online_features(
        features=[f"customer_activity_features:{col}" for col in CUSTOMER_FEATURE_COLS],
        entity_rows=orders[["customer_id"]].to_dict("records"),
    ).to_df()
    if online[CUSTOMER_FEATURE_COLS].isna().any().any():
        raise ValueError("Нет online-признаков: выполните feast apply и scripts.materialize")
    frame = pd.concat([orders.drop(columns=CUSTOMER_FEATURE_COLS, errors="ignore"),
                       online[CUSTOMER_FEATURE_COLS].reset_index(drop=True)], axis=1)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@Champion")
    # Feast Int64 may arrive as object; match the training signature.
    for col in FEATURE_COLS:
        frame[col] = pd.to_numeric(frame[col])
    for col in ("avg_payment_value", "credit_card_ratio"):
        frame[col] = frame[col].astype("float32")
    for col in ("prior_orders_last_7d", "max_installments_hist"):
        frame[col] = frame[col].astype("int64")
    output = orders[["customer_id"]].copy()
    output["fraud_probability"] = model.predict(frame[FEATURE_COLS])
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
