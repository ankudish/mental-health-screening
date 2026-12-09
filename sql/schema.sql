-- =====================================================================
-- Mental-health text classification: database schema (PostgreSQL 16)
-- Logical layers:  raw -> cleaned -> enriched -> features
-- Plus: feature_store (offline store), ml (registry / predictions), monitoring
-- Idempotent: safe to run several times.
-- =====================================================================
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS feature_store;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS monitoring;

-- ---------- RAW LAYER: data exactly as in the source files ----------
CREATE TABLE IF NOT EXISTS raw.mental_health_posts (
    raw_id          BIGSERIAL PRIMARY KEY,
    dataset         TEXT        NOT NULL,              -- 'unbalanced' | 'combined_test'
    source_file     TEXT        NOT NULL,
    source_row_id   TEXT        NOT NULL,              -- Unique_ID or row number in file
    text            TEXT,
    status          TEXT,
    row_hash        CHAR(32)    NOT NULL,              -- md5(text||status) for change detection
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_file, source_row_id)
);

-- ---------- CLEANED LAYER: validated, normalised, de-duplicated ----------
CREATE TABLE IF NOT EXISTS cleaned.posts (
    post_id         BIGINT PRIMARY KEY REFERENCES raw.mental_health_posts(raw_id),
    dataset         TEXT        NOT NULL,
    text            TEXT        NOT NULL,              -- original text (needed for case features)
    text_clean      TEXT        NOT NULL,
    label           TEXT        NOT NULL CHECK (label IN ('Normal','Depression','Suicidal','Anxiety')),
    is_disorder     SMALLINT    NOT NULL CHECK (is_disorder IN (0,1)),
    n_duplicates    INT         NOT NULL DEFAULT 1,
    was_truncated   BOOLEAN     NOT NULL DEFAULT FALSE,
    event_ts        TIMESTAMPTZ NOT NULL,              -- synthetic event time (dataset has none)
    cleaned_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- long texts cannot be b-tree indexed directly -> uniqueness on md5 of the cleaned text
CREATE UNIQUE INDEX IF NOT EXISTS ux_cleaned_posts_text ON cleaned.posts(dataset, md5(text_clean));

-- ---------- ENRICHED LAYER: computed + scraped (lexicon) features ----------
CREATE TABLE IF NOT EXISTS enriched.posts (
    post_id                 BIGINT PRIMARY KEY REFERENCES cleaned.posts(post_id),
    n_chars                 REAL, n_words REAL, n_sentences REAL, avg_word_len REAL,
    type_token_ratio        REAL, upper_ratio REAL, exclaim_count REAL, question_count REAL,
    url_count               REAL,
    first_person_sg_ratio   REAL, first_person_pl_ratio REAL, other_person_ratio REAL,
    negation_ratio          REAL, absolutist_ratio REAL,
    neg_emotion_ratio       REAL, pos_emotion_ratio REAL, has_suicidal_kw REAL,
    lex_depression          REAL, lex_anxiety REAL, lex_suicidal REAL,   -- from web scraping
    is_length_outlier       BOOLEAN NOT NULL DEFAULT FALSE,              -- IQR rule on log(n_words)
    enriched_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- FEATURES LAYER: model-ready dataset with split assignment ----------
CREATE TABLE IF NOT EXISTS features.post_features (
    post_id                 BIGINT PRIMARY KEY REFERENCES cleaned.posts(post_id),
    split                   TEXT NOT NULL CHECK (split IN ('train','val','test','external')),
    text_clean              TEXT NOT NULL,
    -- selected numeric features (see sql/layers.sql + src/etl_pipeline.py)
    log_n_words             REAL, avg_word_len REAL, type_token_ratio REAL, upper_ratio REAL,
    first_person_sg_ratio   REAL, negation_ratio REAL, absolutist_ratio REAL,
    neg_emotion_ratio       REAL, pos_emotion_ratio REAL, has_suicidal_kw REAL,
    lex_depression          REAL, lex_anxiety REAL, lex_suicidal REAL,
    label                   TEXT NOT NULL,
    is_disorder             SMALLINT NOT NULL,
    built_at                TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_post_features_split ON features.post_features(split);

-- ---------- FEATURE STORE (offline) ----------
CREATE TABLE IF NOT EXISTS feature_store.feature_registry (
    feature_name    TEXT PRIMARY KEY,
    feature_view    TEXT NOT NULL,
    dtype           TEXT NOT NULL,
    description     TEXT NOT NULL,
    source          TEXT NOT NULL,
    version         INT  NOT NULL DEFAULT 1,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feature_store.text_features_offline (
    entity_id               BIGINT      NOT NULL,          -- post / anamnesis id
    event_ts                TIMESTAMPTZ NOT NULL,          -- point-in-time of the feature values
    -- the same 13 numeric features the model uses (MODEL_NUMERIC_FEATURES)
    log_n_words             REAL, avg_word_len REAL, type_token_ratio REAL, upper_ratio REAL,
    first_person_sg_ratio   REAL, negation_ratio REAL,
    absolutist_ratio        REAL, neg_emotion_ratio REAL, pos_emotion_ratio REAL,
    has_suicidal_kw         REAL, lex_depression REAL, lex_anxiety REAL, lex_suicidal REAL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (entity_id, event_ts)
);
-- migration for databases created when the store held only 10 features
ALTER TABLE feature_store.text_features_offline
    ADD COLUMN IF NOT EXISTS avg_word_len REAL,
    ADD COLUMN IF NOT EXISTS type_token_ratio REAL,
    ADD COLUMN IF NOT EXISTS upper_ratio REAL;
CREATE INDEX IF NOT EXISTS ix_tfo_event_ts ON feature_store.text_features_offline(event_ts);

CREATE TABLE IF NOT EXISTS feature_store.materialization_log (
    run_id          BIGSERIAL PRIMARY KEY,
    feature_view    TEXT NOT NULL,
    window_start    TIMESTAMPTZ,
    window_end      TIMESTAMPTZ,
    rows_written    INT NOT NULL,
    target          TEXT NOT NULL,                 -- 'offline' | 'redis'
    finished_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- ML: model registry & predictions (written by API / Kafka consumer) ----------
CREATE TABLE IF NOT EXISTS ml.model_registry (
    model_version   TEXT PRIMARY KEY,
    algorithm       TEXT NOT NULL,
    threshold       REAL NOT NULL,
    metrics         JSONB NOT NULL,
    artifact_path   TEXT NOT NULL,
    is_active       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ml.predictions (
    prediction_id    BIGSERIAL PRIMARY KEY,
    message_key      TEXT UNIQUE,                  -- idempotency key (Kafka key / request id)
    entity_id        BIGINT,
    source           TEXT NOT NULL,                -- 'api' | 'kafka'
    model_version    TEXT NOT NULL,
    disorder_proba   REAL NOT NULL,
    is_disorder_pred SMALLINT NOT NULL,
    predicted_label  TEXT,
    true_label       TEXT,                         -- filled when ground truth is known
    latency_ms       REAL,
    kafka_topic      TEXT, kafka_partition INT, kafka_offset BIGINT,
    consumer_id      TEXT,
    features         JSONB,                        -- model inputs, used for drift monitoring
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_predictions_created ON ml.predictions(created_at);

-- ---------- MONITORING ----------
CREATE TABLE IF NOT EXISTS monitoring.drift_reports (
    report_id       BIGSERIAL PRIMARY KEY,
    feature         TEXT NOT NULL,
    psi             REAL NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('ok','warning','alert')),
    reference_n     INT, current_n INT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
