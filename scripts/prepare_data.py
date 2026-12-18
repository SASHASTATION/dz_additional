"""Prepare reproducible demo orders or an existing fraud Parquet dataset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="Parquet с признаками заказов, is_fraud, customer_id, event_timestamp")
    args = parser.parse_args()
    params = yaml.safe_load((ROOT / "dvc_pipeline/params.yaml").read_text())
    rng = np.random.default_rng(params["split"]["random_seed"])
    if args.input:
        df = pd.read_parquet(args.input)
    else:
        n = params["demo"]["n_orders"]
        price = rng.lognormal(4.5, 0.8, n)
        freight = rng.uniform(5, 60, n)
        installments = rng.integers(1, 13, n)
        card = rng.binomial(1, 0.7, n)
        df = pd.DataFrame({
            "customer_id": [f"customer_{i:04d}" for i in rng.integers(0, 200, n)],
            "event_timestamp": pd.date_range("2017-01-01", "2018-06-01", periods=n, tz="UTC"),
            "total_items_count": rng.integers(1, 6, n), "total_products_price": price,
            "total_freight_value": freight, "freight_ratio": freight / price,
            "total_payment_value": price + freight, "max_installments": installments,
            "payment_sequential_count": rng.integers(1, 4, n), "has_credit_card": card,
            "has_voucher": rng.binomial(1, 0.1, n), "has_boleto": 1 - card,
            "order_hour": rng.integers(0, 24, n), "order_dayofweek": rng.integers(0, 7, n),
        })
        score = 1.2 * np.log1p(price) + 0.25 * installments + rng.normal(0, 0.9, n)
        df["is_fraud"] = (score > np.quantile(score, 0.94)).astype("int64")
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)
    df = df.sort_values("event_timestamp").reset_index(drop=True)
    cutoff = pd.Timestamp(params["split"]["test_cutoff_date"], tz="UTC")
    train, test = df[df.event_timestamp < cutoff], df[df.event_timestamp >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Дата cutoff должна разделять данные на непустые train/test")
    out = ROOT / "dvc_pipeline/data"
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train_fraud.parquet", index=False)
    test.to_parquet(out / "test_fraud.parquet", index=False)
    # Historical aggregates use strictly earlier orders, never the current order or labels.
    history = []
    for customer, orders in df.groupby("customer_id", sort=True):
        orders = orders.set_index("event_timestamp").sort_index()
        past = orders.shift(1)
        frame = pd.DataFrame({
            "customer_id": customer,
            "prior_orders_last_7d": orders.total_payment_value.rolling("7D", closed="left").count().fillna(0).astype("int64"),
            "avg_payment_value": past.total_payment_value.expanding().mean().fillna(0).astype("float32"),
            "max_installments_hist": past.max_installments.cummax().fillna(0).astype("int64"),
            "credit_card_ratio": past.has_credit_card.expanding().mean().fillna(0).astype("float32"),
        })
        frame["created_timestamp"] = frame.index
        history.append(frame.reset_index())
    pd.concat(history, ignore_index=True).to_parquet(out / "customer_features.parquet", index=False)
    print(f"Источник: {'Parquet ' + str(args.input) if args.input else 'СИНТЕТИЧЕСКОЕ ДЕМО'}; train={len(train)}, test={len(test)}")


if __name__ == "__main__":
    prepare()
