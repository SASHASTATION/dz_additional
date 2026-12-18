"""Register a logged PyFunc model and assign its version the Champion alias."""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id: str):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    version = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_MODEL_NAME)
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL_NAME, "Champion", version.version)
    print(f"Champion: {REGISTERED_MODEL_NAME}, версия {version.version}")
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    promote_to_champion(parser.parse_args().run_id)
