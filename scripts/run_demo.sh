#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --frozen
if [[ ! -d .dvc ]]; then
  uv run dvc init --no-scm
fi
uv run dvc repro dvc_pipeline/dvc.yaml
COMPOSE_BAKE=false docker compose up -d --build
ready=0
for attempt in {1..60}; do
  if curl --silent --fail http://localhost:5001/health >/dev/null; then
    ready=1
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  docker compose logs --tail=50 mlflow
  echo 'MLflow не стал доступен на localhost:5001' >&2
  exit 1
fi
uv run feast -c feature_store apply
uv run python -m scripts.materialize
uv run python -m training.train_optuna --n-trials "${N_TRIALS:-3}" --promote
uv run python -m training.predict_online
echo 'Готово. MLflow UI: http://localhost:5001'
