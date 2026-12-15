# Система оценки наличия расстройств по анамнезу (здравоохранение, вариант Г)

Система находит признаки ментальных расстройств (тревожность, депрессия, суицидальные мысли) в текстах анамнеза.
Она покрывает весь цикл: сбор требований → слои данных в PostgreSQL → Feature Store (PostgreSQL + Redis) → обучение и подбор моделей → REST API → потоковая обработка в Kafka → мониторинг → Docker Compose.

**Бизнес-требования:** Recall ≥ 0.85 · FPR < 0.15 · режим Real Time · инференс < 300 мс.
**Проектные требования:** объяснение предсказаний, защита данных, повторное обучение, хранение результатов только с разрешения, интеграция с ИС здравоохранения. Полностью — в разделе 3 отчёта (сдаётся отдельно).

Система не ставит диагноз: это инструмент поддержки решений специалиста.

## Результаты

| Выборка | ROC-AUC | Recall | FPR | Требования |
|---|---|---|---|---|
| test (hold-out, 7 262) | 0.9892 | **0.973** | **0.086** | ✅ |
| external (независимый, 992), порог из val | 0.9711 | 0.985 | 0.315 | ❌ сдвиг домена |
| external после перекалибровки порога (50/50) | — | 0.936 | 0.101 | ✅ |

Финальная модель — **одна LightGBM на 4 класса** (Normal / Anxiety / Depression / Suicidal; TF-IDF 1–2-граммы + 13 психолингвистических
и лексиконных признаков). Вероятность расстройства = 1 − P(Normal) сравнивается с порогом, подобранным на val; из тех же вероятностей —
тип состояния (macro-F1 0.816 на test, 0.788 на external) и P(Suicidal) для приоритета в Kafka. Одна модель не уступает бинарной
LightGBM (`src/experiments/single_model.py`) и лучше LogReg в определении типа (`src/experiments/condition_compare.py`).
Латентность полного ответа вместе с объяснением (TreeSHAP по деревьям класса Normal): p50 / p95 — 37.7 / 41.3 мс.

Бинарное сравнение алгоритмов (выбор семейства):

| Модель (после подбора) | CV ROC-AUC | val ROC-AUC | val FPR при Recall = 0.85 |
|---|---|---|---|
| Logistic Regression | 0.9831 | 0.9823 | 0.0242 |
| Linear SVM | 0.9832 | 0.9823 | 0.0242 |
| LightGBM | 0.9875 | 0.9871 | 0.0134 |
| MLP (SVD+NN) | 0.9773 | 0.9754 | 0.0332 |

Гипотезы: H1 ✅ H2 ✅ H3 ❌ H4 ✅ H5 ❌ H6 ✅ (подробно в `reports/hypotheses.json` и в отчёте).
Главная находка: в external Normal-тексты длиннее, чем в train (медиана 28 слов против 11), из-за этого при пороге из val растёт FPR.
Ранжирование сохраняется: после перекалибровки порога требования выполняются. PSI-монитор поднимает alert по `log_n_words`.


## Архитектура

![architecture](docs/architecture.png)

| Слой | Технологии | Где в коде |
|---|---|---|
| Источники | Kaggle CSV (обучение); новые запросы из МИС, анкет и чата (JSON) | `data/raw`, `api/`, `streaming/` |
| Обогащение | лексикон состояний: веб-скрейпинг NIMH + MedlinePlus (гос. источники США, public domain), офлайн, с версией | `src/features/lexicon.py`, `data/external/` |
| Слои данных | PostgreSQL 16: `raw` → `cleaned` → `enriched` → `features` | `sql/schema.sql`, `sql/layers.sql`, `src/etl_pipeline.py` |
| Feature Store | offline: PostgreSQL (backfill, point-in-time); online: Redis; Python API | `src/feature_store/`, `sql/layers.sql` |
| ML | scikit-learn, LightGBM: LogReg / Linear SVM / LightGBM / MLP, RandomizedSearchCV | `src/models/`, `notebooks/02-04` |
| Сервинг | FastAPI + pydantic, Prometheus-метрики | `api/` |
| Стриминг | Kafka (KRaft): идемпотентный producer, consumer group с commit после записи в БД, DLQ | `streaming/` |
| Мониторинг | Prometheus + alert rules, PSI-дрейф, журнал предсказаний | `deployment/`, `src/monitoring/` |

## Структура репозитория

```
├── README.md, requirements.txt, .env.example, docker-compose.yml, pytest.ini
├── data/
│   ├── raw/            исходные CSV (Kaggle)
│   ├── external/       лексикон из веб-скрейпинга (condition_lexicon.json)
│   └── samples/        пример features-слоя
├── sql/                schema.sql (схемы и таблицы), layers.sql (функции слоёв и Feature Store), queries.sql
├── notebooks/          01_data_preparation · 02_baseline_model · 03_model_experiments · 04_final_model
├── src/
│   ├── data/           загрузка в raw, очистка, EDA
│   ├── features/       психолингвистические признаки, лексикон (скрейпинг), сборка признаков
│   ├── feature_store/  offline (PG), online (Redis), client API
│   ├── models/         пайплайны, метрики, обучение и подбор, оценка, Predictor
│   ├── experiments/    проверка гипотез, A/B-тест
│   ├── monitoring/     журнал предсказаний, PSI-дрейф
│   └── etl_pipeline.py
├── api/                FastAPI-сервис
├── demo/mis/           демо-страница МИС: ввод анамнеза с оценкой в реальном времени
├── streaming/          Kafka producer / consumer
├── tests/              unit и integration тесты
├── deployment/         Dockerfile, Prometheus, alert rules
├── models/             артефакты модели + model_card.json (версии, sha256, метрики)
├── reports/            JSON с результатами ETL, EDA, экспериментов, гипотез и A/B
└── docs/               architecture.png, experiment_plan.md, скрипты сборки отчёта и презентации
```

## Быстрый старт

### 1. Всё в Docker

```bash
cp .env.example .env                                    # затем впишите в .env свой API_KEY и PSEUDONYM_SALT
docker compose up -d postgres redis kafka kafka-init   # инфраструктура
docker compose --profile jobs run etl                  # CSV -> raw -> cleaned -> enriched -> features -> Feature Store
docker compose up -d api consumer prometheus           # API (localhost:8000), 2 консьюмера, Prometheus (localhost:9090)
docker compose --profile jobs run producer             # отправить 500 текстов в Kafka
docker compose --profile jobs run drift-monitor        # отчёт о дрейфе (PSI)
```

Документация API (Swagger): http://localhost:8000/docs

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -H "X-API-Key: $API_KEY" \
  -d '{"text": "I cannot sleep, I feel empty and hopeless", "patient_id": 42, "consent_to_store": false}'
```

* Если в `.env` задан `API_KEY`, все эндпоинты, кроме `/health` и `/metrics`, требуют заголовок `X-API-Key`.
* В ответе есть `explanation`: топ-5 признаков с вкладом в решение.
* Текст не сохраняется. Результат пишется в `ml.predictions` только при `consent_to_store: true`, а `patient_id` заменяется псевдонимом (HMAC-SHA256 с `PSEUDONYM_SALT`).
* После переобучения (`python -m src.models.train --stage final` регистрирует версию в `ml.model_registry`) новая модель подхватывается без перезапуска API: `POST /model/reload`. Запрос обновляет все процессы API и отвечает, только когда переключились все; если новая модель повреждена, работает прежняя. Папка `models/` подключена к контейнерам, образ пересобирать не нужно. Консьюмеры читают модель при старте: `docker compose restart consumer`.

**Два канала приёма анамнеза:**

| | Синхронный | Асинхронный |
|---|---|---|
| Для чего | врач на приёме, ответ нужен сразу | поток анкет, чата, выгрузок из МИС |
| Вход | `POST /predict` | `POST /anamnesis` → Kafka (priority / standard, решает модель) |
| Ответ | результат в ответе | `202` + `message_key`; результат — `GET /anamnesis/{message_key}` |

```bash
set -a; source .env; set +a      # подтянуть API_KEY в shell
curl -s -X POST localhost:8000/anamnesis -H 'Content-Type: application/json' -H "X-API-Key: $API_KEY" \
  -d '{"text": "I wake up at 4 am and cannot stop worrying", "patient_id": 101, "source": "intake_form"}'
curl -s localhost:8000/anamnesis/<message_key из ответа> -H "X-API-Key: $API_KEY"
```

**Приоритет в Kafka решает модель.** Текст уходит в `anamnesis.incoming.priority`, если модель видит сигнал расстройства
и P(Suicidal) ≥ порога из `models/model_card.json` (раздел `routing`). Порог подбирается на val: максимум найденных
суицидальных текстов при условии, что в priority попадает не больше 30 % потока. Сейчас порог 0.30: на test модель
находит 85 % суицидальных текстов (external — 85 %), прежнее правило по ключевым фразам — 49 % (`reports/routing.json`).
Известное ограничение: бытовые идиомы со словом «die» модель часто считает срочными (`src/experiments/keyword_flag.py`). Если модель
не загружена, работает запасное правило по ключевым фразам. Ответ `POST /anamnesis` показывает `routing_method`
и `suicidal_probability`, а сообщение в Kafka несёт поле `routing`. Порог пересчитывается при обучении
(`--stage final`); для уже обученной модели: `python -m src.models.routing`.

### Демо: рабочее место врача (МИС)

```bash
docker compose --profile demo up -d mis-demo           # http://localhost:8050
```

Страница изображает внешнюю МИС: врач вводит анамнез, вероятность расстройства обновляется во время ввода. Сервер страницы
(`demo/mis/app.py`) вызывает `POST /predict`, поэтому ключ API в браузер не попадает; тексты и оценки не сохраняются.
Пациенты вымышленные, примеры подобраны и проверены на модели. Только английский текст. На обычных медицинских жалобах
модель может давать ложные тревоги (например, «renew a prescription for allergy pills»): она обучена на постах, а не на анамнезах.

### Проверка слоёв данных и стриминга

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT * FROM monitoring.v_layer_counts"'
docker compose exec redis redis-cli HGETALL fs:text_features:42
docker compose exec kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server kafka:9092 --describe --group mh-scoring-consumers
docker compose exec kafka /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server kafka:9092 --topic anamnesis.dlq
```

Kafka в браузере (необязательно): `docker compose --profile tools up -d kafka-ui` → http://localhost:8080.
Там видны топики и сообщения, группа `mh-scoring-consumers` с отставанием (lag) по разделам и топик `anamnesis.dlq`.
Режим только для чтения: из интерфейса нельзя удалить топик или отправить сообщение.

### 2. Локальная разработка

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d postgres redis kafka kafka-init
python -m src.features.lexicon          # (необязательно) заново собрать лексикон с NIMH и MedlinePlus
python -m src.etl_pipeline              # слои данных + Feature Store
python -m src.data.eda                  # EDA: графики в docs/figures, сводка в reports/eda_summary.json
python -m src.models.train --stage all  # baseline -> сравнение -> подбор (~40 мин) -> финальная модель
python -m src.experiments.hypotheses    # проверка гипотез H1-H6
python -m src.experiments.ab_test       # размер выборки и офлайн-симуляция A/B
uvicorn api.main:app --reload           # API
python -m streaming.consumer & python -m streaming.producer --split external --limit 500
```

Ноутбуки: `python notebooks/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`

#### Обновление лексикона (обогащение)

Лексикон `data/external/condition_lexicon.json` собирается веб-скрейпингом страниц NIMH и MedlinePlus
(сводки MedlinePlus берутся через официальный веб-сервис NLM). Он хранится в git с версией (дата + sha256),
поэтому ETL и обучение работают без интернета. Обновлять его нужно раз в квартал или при изменении страниц-источников:

```bash
docker compose --profile jobs run lexicon   # пересобрать; скрипт покажет, сколько слов добавлено и удалено
docker compose --profile jobs run etl       # пересчитать lex_* в слоях enriched/features и в Feature Store
python -m src.models.train --stage all      # переобучить; версия лексикона попадёт в model_card.json
python -m src.experiments.hypotheses        # сравнить с текущей моделью (H3, метрики на test/external)
# если новая модель не хуже: python -m src.models.registry, затем POST /model/reload
# и docker compose restart consumer
```

Если лексикон заменён, а модель не переобучена, API откажется её загружать (`ModelIntegrityError`): признаки `lex_*`
должны считаться тем же словарём, что и при обучении.

### 3. Тесты

```bash
pytest --cov --cov-report=term          # unit + integration (integration-тесты пропускаются, если нет PG, Redis или Kafka)
pytest -m "not integration"             # только unit
```

## Документация

* [docs/architecture.png](docs/architecture.png): архитектурная диаграмма (1.2)
* [docs/experiment_plan.md](docs/experiment_plan.md): гипотезы и дизайн A/B-теста (1.3)
* Отчёт и презентация сдаются отдельно и в репозиторий не входят. PDF собираются из `reports/*.json`: `python docs/build_report.py` и `python docs/build_presentation.py`
* [models/model_card.json](models/model_card.json): версия модели, гиперпараметры, метрики, sha256, версии библиотек

## Важно

Модель — инструмент **скрининга**, а не диагностики: положительный результат проверяет специалист.
Датасет состоит из постов в соцсетях на английском. Для клинического применения модель нужно дообучить на реальных анамнезах.
