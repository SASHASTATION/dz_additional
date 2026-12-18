"""Custom PyFunc accepts an assembled feature DataFrame and returns P(fraud)."""

import mlflow.pyfunc
import numpy as np
import pandas as pd


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return self.model.predict_proba(model_input)[:, 1]
