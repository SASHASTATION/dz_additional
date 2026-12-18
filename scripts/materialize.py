"""Materialize the latest snapshot of a historical demo after feast apply."""

from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore

ROOT = Path(__file__).resolve().parents[1]


def main():
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    df = pd.read_parquet(ROOT / "dvc_pipeline/data/customer_features.parquet")
    # Use the dataset's timestamps so historical demo data is included as well.
    start = df.event_timestamp.min().to_pydatetime() - timedelta(seconds=1)
    end = df.event_timestamp.max().to_pydatetime() + timedelta(seconds=1)
    store.materialize(start_date=start, end_date=end)
    print(f"Материализован исторический демоснимок до {end.isoformat()}")


if __name__ == "__main__":
    main()
