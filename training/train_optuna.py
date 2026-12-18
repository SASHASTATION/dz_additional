"""Optuna cross-validation with nested MLflow runs and a Custom PyFunc artifact."""

import argparse
import os
import tempfile
from pathlib import Path

import catboost
import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from training.pyfunc_model import FraudPyFuncModel

ROOT = Path(__file__).resolve().parents[1]
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
ORDER_FEATURE_COLS = [
    "total_items_count", "total_products_price", "total_freight_value",
    "freight_ratio", "total_payment_value", "max_installments",
    "payment_sequential_count", "has_credit_card", "has_voucher", "has_boleto",
    "order_hour", "order_dayofweek",
]

CUSTOMER_FEATURE_COLS = ["prior_orders_last_7d", "avg_payment_value", "max_installments_hist", "credit_card_ratio"]
FEATURE_COLS = ORDER_FEATURE_COLS + CUSTOMER_FEATURE_COLS


def load_data():
    path = Path(os.getenv("TRAIN_DATA_PATH", ROOT / "dvc_pipeline/data/train_fraud.parquet"))
    if not path.exists():
        raise FileNotFoundError(f"Нет {path}. Выполните uv run dvc repro dvc_pipeline/dvc.yaml")
    from feast import FeatureStore
    df = pd.read_parquet(path)
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    historical = store.get_historical_features(
        entity_df=df[["customer_id", "event_timestamp"]],
        features=[f"customer_activity_features:{col}" for col in CUSTOMER_FEATURE_COLS],
    ).to_df()
    df = df.merge(historical, on=["customer_id", "event_timestamp"], how="left", validate="one_to_one")
    if df[CUSTOMER_FEATURE_COLS].isna().any().any():
        raise ValueError("Feast не вернул все исторические признаки")
    return df


def run_hpo_study(n_trials: int = 5):
    if n_trials < 1:
        raise ValueError("n_trials должен быть положительным")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    df = load_data()
    X, y = df[FEATURE_COLS].copy(), df["is_fraud"].copy()
    if set(y.unique()) != {0, 1} or y.value_counts().min() < 3:
        raise ValueError("Для 3-fold CV нужно хотя бы по 3 объекта классов 0 и 1")
    iterations = 30 if os.getenv("HPO_FAST") == "1" else 300
    common = dict(iterations=iterations, verbose=False, random_seed=42, thread_count=2,
                  allow_writing_files=False)
    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_params({"n_trials": n_trials, "iterations": iterations, "cv_folds": 3,
                           "random_seed": 42, "train_rows": len(df)})

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                scores = []
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                    y_train = y.iloc[train_idx]
                    weight = float((y_train == 0).sum() / (y_train == 1).sum())
                    model = CatBoostClassifier(**common, **params, scale_pos_weight=weight)
                    model.fit(X.iloc[train_idx], y_train)
                    score = average_precision_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:, 1])
                    scores.append(score)
                    mlflow.log_metric("fold_pr_auc", score, step=fold)
                mean_pr_auc = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", mean_pr_auc)
                return mean_pr_auc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)
        weight = float((y == 0).sum() / (y == 1).sum())
        mlflow.log_param("scale_pos_weight", weight)
        best_model = CatBoostClassifier(**common, **study.best_params, scale_pos_weight=weight)
        best_model.fit(X, y)
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.cbm"
            best_model.save_model(str(model_path))
            mlflow.pyfunc.log_model(
                name="model", python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                code_paths=[str(ROOT / "training")],
                signature=infer_signature(X, best_model.predict_proba(X)[:, 1]),
                input_example=X.head(5),
                pip_requirements=[f"mlflow=={mlflow.__version__}", f"catboost=={catboost.__version__}",
                                  f"pandas=={pd.__version__}", f"numpy=={np.__version__}"],
            )
        run_id = parent_run.info.run_id
        print(f"Лучший PR-AUC CV: {study.best_value:.4f}; RUN_ID={run_id}")
        return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--promote", action="store_true", help="Назначить модель Champion после обучения")
    args = parser.parse_args()
    run_id = run_hpo_study(args.n_trials)
    if args.promote:
        from training.promote_model import promote_to_champion
        promote_to_champion(run_id)
