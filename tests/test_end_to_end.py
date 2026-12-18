"""Integration checks against a temporary SQLite tracking store (no Docker)."""

import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient


def test_feast_definitions_and_historical_join(tmp_path):
    from feast import FeatureStore
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("hw_features", root / "feature_store/features.py")
    defs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(defs)
    source = tmp_path / "customers.parquet"
    times = pd.to_datetime(["2026-01-01", "2026-01-03"], utc=True)
    pd.DataFrame({
        "customer_id": ["c1", "c1"], "event_timestamp": times, "created_timestamp": times,
        "prior_orders_last_7d": [1, 7], "avg_payment_value": np.array([10, 70], dtype="float32"),
        "max_installments_hist": [2, 8], "credit_card_ratio": np.array([0.5, 1], dtype="float32"),
    }).to_parquet(source)
    from feast import FileSource
    defs.customer_activity_fv.batch_source = FileSource(
        name="customer_stats_source", path=str(source), timestamp_field="event_timestamp",
        created_timestamp_column="created_timestamp",
    )
    (tmp_path / "feature_store.yaml").write_text(
        "project: test_features\nprovider: local\nregistry: registry.db\n"
        "offline_store:\n  type: file\nonline_store:\n  type: sqlite\n  path: online.db\n"
    )
    store = FeatureStore(repo_path=str(tmp_path))
    store.apply([defs.customer_entity, defs.customer_activity_fv])
    result = store.get_historical_features(
        entity_df=pd.DataFrame({"customer_id": ["c1"], "event_timestamp": pd.to_datetime(["2026-01-02"], utc=True)}),
        features=["customer_activity_features:prior_orders_last_7d"],
    ).to_df()
    assert result.prior_orders_last_7d.tolist() == [1], "Будущие признаки не должны попадать в прошлое"


def test_registered_champion_pyfunc_roundtrip(tmp_path, monkeypatch):
    from training import train_optuna, promote_model
    uri = f"sqlite:///{tmp_path / 'registry.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("HPO_FAST", "1")
    monkeypatch.setattr(train_optuna, "MLFLOW_TRACKING_URI", uri)
    rng = np.random.default_rng(42)
    data = pd.DataFrame({c: rng.normal(size=90) for c in train_optuna.FEATURE_COLS})
    data["is_fraud"] = (data.total_payment_value > 0.6).astype(int)
    monkeypatch.setattr(train_optuna, "load_data", lambda: data)
    run_id = train_optuna.run_hpo_study(1)
    version = promote_model.promote_to_champion(run_id)
    client = MlflowClient(tracking_uri=uri)
    assert client.get_model_version_by_alias(promote_model.REGISTERED_MODEL_NAME, "Champion").version == version.version
    model = mlflow.pyfunc.load_model(f"models:/{promote_model.REGISTERED_MODEL_NAME}@Champion")
    X = data[train_optuna.FEATURE_COLS].head(10)
    np.testing.assert_allclose(model.predict(X), model.unwrap_python_model().model.predict_proba(X)[:, 1])
    runs = client.search_runs([client.get_run(run_id).info.experiment_id])
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == run_id]
    assert len(children) == 1
    assert 0 < children[0].data.metrics["val_pr_auc"] <= 1
    assert {"depth", "learning_rate", "l2_leaf_reg"} <= children[0].data.params.keys()
