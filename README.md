# ДЗ 07: Feast, DVC, Optuna и MLflow

Готовый самостоятельный пример OlistGuard. DVC создаёт train/test и исторические
признаки покупателей; Feast хранит историю в Parquet и последний снимок в Redis.
Optuna подбирает CatBoost по средней PR-AUC (average precision) трёх стратифицированных
фолдов. Каждый trial — nested MLflow run. Лучшая модель переобучается на train,
сохраняется как Custom PyFunc и регистрируется с alias `Champion`.

По умолчанию используются **синтетические данные**, поскольку в исходном шаблоне
отсутствует `../common`. Это проверка инфраструктуры, а не оценка качества на Olist.
Подготовка воспроизводима: seed, cutoff и число заказов находятся в
`dvc_pipeline/params.yaml`. Test отделён по времени и не используется в HPO.

## Запуск одной командой

Запустите Docker Desktop, затем в терминале из этой папки:

```bash
bash scripts/run_demo.sh
```

Скрипт установит зависимости, подготовит данные, поднимет сервисы, дождётся MLflow,
применит Feast, запишет признаки в Redis, обучит и зарегистрирует Champion и
покажет пять предсказаний. Быстрый вариант:
`HPO_FAST=1 N_TRIALS=1 bash scripts/run_demo.sh`.

## Запуск по шагам

Требуются Python 3.11, uv, Docker Desktop / Docker Compose. Выполнять из этой папки.
Docker Desktop должен быть запущен. При первой сборке MinIO компилируется из
фиксированного официального релиза; это может занять несколько минут. Для Compose явно задано имя проекта, поэтому
русское имя папки не мешает запуску. `COMPOSE_BAKE=false` обходит ошибку
BuildKit sharedkey с не-ASCII путями в Docker Compose 2.40.

```bash
uv sync --frozen
# Только при первом запуске, когда ещё нет .dvc:
uv run dvc init --no-scm
uv run dvc repro dvc_pipeline/dvc.yaml

COMPOSE_BAKE=false docker compose up -d --build
# Дождаться готовности MLflow:
curl --fail http://localhost:5001/health

uv run feast -c feature_store apply
uv run python -m scripts.materialize
uv run python -m training.train_optuna --n-trials 3 --promote
uv run python -m training.predict_online
```

Если `.dvc` уже есть, пропустите `dvc init`. Повторный `dvc repro` не пересоздаёт
неизменившиеся данные. В архиве без DVC cache для восстановления выходов выполните
`uv run dvc repro --force dvc_pipeline/dvc.yaml`.

Сервисы:

| Сервис | Адрес | Учётные данные |
| --- | --- | --- |
| MLflow UI | http://localhost:5001 | — |
| MinIO console | http://localhost:9001 | `minio_admin` / `minio_password` |
| MinIO S3 API | http://localhost:9000 | те же |
| Redis | localhost:6379 | — |
| Postgres | localhost:5432 | `mlflow_user` / `mlflow_password`, БД `mlflow_db` |

Внешний порт MLflow — 5001, поскольку на macOS порт 5000 может занимать
Control Center / AirPlay. Внутри контейнера MLflow слушает 5000.

MLflow проксирует артефакты в MinIO: клиенту не нужны S3 credentials.
Во вкладке Experiments откройте `olistguard_fraud_hpo`: parent run содержит
`best_pr_auc`, дочерние `trial_*` — `depth`, `learning_rate`, `l2_leaf_reg`,
`val_pr_auc` и метрики фолдов. Models → `OlistGuard_FraudClassifier` показывает
версию с alias `Champion`. `--promote` явно назначает лучшую модель текущего
исследования, без автоматического сравнения с прежним Champion.

Запуск без автоматического продвижения и отдельная регистрация:

```bash
uv run python -m training.train_optuna --n-trials 5
# RUN_ID напечатан при обучении:
uv run python -m training.promote_model RUN_ID
```

Для быстрой проверки обучения: `HPO_FAST=1 uv run python -m training.train_optuna --n-trials 1 --promote`.
`MLFLOW_TRACKING_URI` переопределяет адрес сервера (по умолчанию `http://localhost:5001`).

## Данные и Feast

`feature_store/features.py` содержит Entity `customer_id` и FeatureView
`customer_activity_features`: число прошлых заказов за 7 дней, средний платёж,
максимальное число рассрочек и долю кредитных карт. Агрегаты используют строго
предыдущие заказы; таргет в них не входит. Обучение получает эти четыре признака
через `get_historical_features` с point-in-time join и объединяет их с 12
признаками заказа. Применить схему нужно **до обучения**.

Демоданные исторические (2017–2018). `scripts.materialize` использует полный
диапазон дат датасета и записывает последний доступный снимок в Redis.
Для свежих данных дальнейшие обновления делаются через:

```bash
uv run feast -c feature_store materialize-incremental "$(date -u +%Y-%m-%dT%H:%M:%S)"
```

`predict_online` демонстрирует получение **последних** online-признаков и
скоринг PyFunc. Первые строки test здесь служат примерами входа; этот вызов
не оценивает историческое качество, поскольку online-снимок может содержать
более позднюю историю. Для оценки на test нужен исторический join, как при обучении.

Свой Parquet должен содержать 12 колонок `ORDER_FEATURE_COLS` из
`training/train_optuna.py`, бинарный `is_fraud`, строковый `customer_id` и
`event_timestamp`. Одна строка — один заказ; пара customer/timestamp уникальна.
Подстройте cutoff под даты своих данных. Для воспроизводимого DVC-пайплайна
сохраните исходник в `dvc_pipeline/raw/orders.parquet`, добавьте его в `deps`
стадии preprocess и замените её `cmd` на
`python ../scripts/prepare_data.py --input raw/orders.parquet`, затем выполните
`dvc repro`, `feast apply` и материализацию заново.

## Проверка без Docker

```bash
uv run pytest tests/ -v
```

Тесты проверяют конфиги, реальные nested runs, PR-AUC, загрузку CatBoost в
PyFunc, регистрацию/загрузку Champion и Feast point-in-time join. Используются
временные SQLite backend/online store; Docker для тестов не нужен.

## DVC remote (необязательно)

Локальная версия данных фиксируется в `dvc_pipeline/dvc.lock`. Для S3 remote
в MinIO после запуска Compose:

```bash
uv run dvc remote add -d minio s3://dvc-storage
uv run dvc remote modify minio endpointurl http://localhost:9000
uv run dvc remote modify --local minio access_key_id minio_admin
uv run dvc remote modify --local minio secret_access_key minio_password
uv run dvc push
```

Для сдачи сохраните код, `uv.lock`, `.dvc/config`, `dvc.yaml`, `params.yaml` и
`dvc.lock` в Git; cache и локальные credentials не коммитьте. `--no-scm` позволяет
выполнять ДЗ в папке без Git. В уже созданном Git-репозитории можно использовать
обычный `dvc init`.

## Остановка и занятые порты

```bash
docker compose down
```

Volumes сохраняются. Порты 5001, 9000, 9001, 6379 и 5432 должны быть свободны.
Если они заняты другими домашками, остановите соответствующие сервисы или измените
host-порты и клиентские настройки. ClickHouse не требуется; дополнительный
профиль `docker compose --profile with-local-ch up -d` добавляет его на 8123.

API сохранения Custom PyFunc: [документация MLflow](https://www.mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html).
