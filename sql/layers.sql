-- =====================================================================
-- Layer transformations that run inside PostgreSQL.
-- (Python does the text cleaning / NLP features — see src/etl_pipeline.py —
--  SQL builds the features layer, views and the feature-store functions.)
-- =====================================================================

-- ---------- Synthetic event time for history emulation ----------
-- The source dataset has no timestamps; we spread records deterministically over 2024
-- so that point-in-time feature retrieval and backfills can be demonstrated.
CREATE OR REPLACE FUNCTION cleaned.synthetic_event_ts(p_post_id BIGINT)
RETURNS TIMESTAMPTZ LANGUAGE sql IMMUTABLE AS $$
    SELECT TIMESTAMPTZ '2024-01-01 00:00:00+00'
           + make_interval(secs => ((p_post_id * 7919) % (366 * 86400))::double precision)
$$;

-- ---------- FEATURES layer: selection of features + deterministic split ----------
-- Split: external hold-out = combined_test file; the rest is split 70/15/15 by a hash of post_id,
-- stratified by label (hash is computed inside each label group).
CREATE OR REPLACE FUNCTION features.build_post_features(p_val_share REAL DEFAULT 0.15,
                                                        p_test_share REAL DEFAULT 0.15)
RETURNS INT LANGUAGE plpgsql AS $$
DECLARE n INT;
BEGIN
    TRUNCATE features.post_features;
    WITH ranked AS (
        SELECT c.post_id, c.dataset, c.text_clean, c.label, c.is_disorder,
               percent_rank() OVER (PARTITION BY c.dataset, c.label
                                    ORDER BY md5(c.post_id::text)) AS pr
        FROM cleaned.posts c
    )
    INSERT INTO features.post_features (
        post_id, split, text_clean, log_n_words, avg_word_len, type_token_ratio, upper_ratio,
        first_person_sg_ratio, negation_ratio, absolutist_ratio, neg_emotion_ratio,
        pos_emotion_ratio, has_suicidal_kw, lex_depression, lex_anxiety, lex_suicidal,
        label, is_disorder)
    SELECT r.post_id,
           CASE WHEN r.dataset = 'combined_test' THEN 'external'
                WHEN r.pr < p_test_share THEN 'test'
                WHEN r.pr < p_test_share + p_val_share THEN 'val'
                ELSE 'train' END,
           r.text_clean,
           ln(1 + e.n_words), e.avg_word_len, e.type_token_ratio, e.upper_ratio,
           e.first_person_sg_ratio, e.negation_ratio, e.absolutist_ratio, e.neg_emotion_ratio,
           e.pos_emotion_ratio, e.has_suicidal_kw, e.lex_depression, e.lex_anxiety, e.lex_suicidal,
           r.label, r.is_disorder
    FROM ranked r JOIN enriched.posts e USING (post_id);
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END $$;

-- ---------- Views for analysts ----------
CREATE OR REPLACE VIEW features.v_split_balance AS
SELECT split, label, count(*) AS n,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY split), 2) AS pct
FROM features.post_features GROUP BY split, label ORDER BY split, label;

CREATE OR REPLACE VIEW monitoring.v_layer_counts AS
SELECT 'raw' AS layer, count(*) AS n FROM raw.mental_health_posts
UNION ALL SELECT 'cleaned', count(*) FROM cleaned.posts
UNION ALL SELECT 'enriched', count(*) FROM enriched.posts
UNION ALL SELECT 'features', count(*) FROM features.post_features
UNION ALL SELECT 'feature_store_offline', count(*) FROM feature_store.text_features_offline;

-- ---------- FEATURE STORE: backfill of historical values ----------
-- Fills the offline store for a time window from the enriched layer (idempotent upsert).
CREATE OR REPLACE FUNCTION feature_store.backfill_text_features(p_from TIMESTAMPTZ, p_to TIMESTAMPTZ)
RETURNS INT LANGUAGE plpgsql AS $$
DECLARE n INT;
BEGIN
    INSERT INTO feature_store.text_features_offline AS t (
        entity_id, event_ts, log_n_words, avg_word_len, type_token_ratio, upper_ratio,
        first_person_sg_ratio, negation_ratio, absolutist_ratio,
        neg_emotion_ratio, pos_emotion_ratio, has_suicidal_kw, lex_depression, lex_anxiety, lex_suicidal)
    SELECT c.post_id, c.event_ts, ln(1 + e.n_words), e.avg_word_len, e.type_token_ratio, e.upper_ratio,
           e.first_person_sg_ratio, e.negation_ratio,
           e.absolutist_ratio, e.neg_emotion_ratio, e.pos_emotion_ratio, e.has_suicidal_kw,
           e.lex_depression, e.lex_anxiety, e.lex_suicidal
    FROM cleaned.posts c JOIN enriched.posts e USING (post_id)
    WHERE c.event_ts >= p_from AND c.event_ts < p_to
    ON CONFLICT (entity_id, event_ts) DO UPDATE SET
        log_n_words = EXCLUDED.log_n_words, avg_word_len = EXCLUDED.avg_word_len,
        type_token_ratio = EXCLUDED.type_token_ratio, upper_ratio = EXCLUDED.upper_ratio,
        first_person_sg_ratio = EXCLUDED.first_person_sg_ratio,
        negation_ratio = EXCLUDED.negation_ratio, absolutist_ratio = EXCLUDED.absolutist_ratio,
        neg_emotion_ratio = EXCLUDED.neg_emotion_ratio, pos_emotion_ratio = EXCLUDED.pos_emotion_ratio,
        has_suicidal_kw = EXCLUDED.has_suicidal_kw, lex_depression = EXCLUDED.lex_depression,
        lex_anxiety = EXCLUDED.lex_anxiety, lex_suicidal = EXCLUDED.lex_suicidal,
        created_at = now();
    GET DIAGNOSTICS n = ROW_COUNT;
    INSERT INTO feature_store.materialization_log(feature_view, window_start, window_end, rows_written, target)
    VALUES ('text_features', p_from, p_to, n, 'offline');
    RETURN n;
END $$;

-- Backfill month by month over a range (e.g. the whole history).
CREATE OR REPLACE FUNCTION feature_store.backfill_range_monthly(p_from DATE, p_to DATE)
RETURNS TABLE(month_start DATE, rows_written INT) LANGUAGE plpgsql AS $$
DECLARE m DATE := date_trunc('month', p_from)::date;
BEGIN
    WHILE m < p_to LOOP
        month_start := m;
        rows_written := feature_store.backfill_text_features(m::timestamptz, (m + INTERVAL '1 month')::timestamptz);
        RETURN NEXT;
        m := (m + INTERVAL '1 month')::date;
    END LOOP;
END $$;

-- Point-in-time lookup: latest feature values for an entity as of a moment.
CREATE OR REPLACE FUNCTION feature_store.get_features_as_of(p_entity BIGINT, p_as_of TIMESTAMPTZ)
RETURNS SETOF feature_store.text_features_offline LANGUAGE sql STABLE AS $$
    SELECT * FROM feature_store.text_features_offline
    WHERE entity_id = p_entity AND event_ts <= p_as_of
    ORDER BY event_ts DESC LIMIT 1
$$;

-- ---------- Registry of feature definitions ----------
INSERT INTO feature_store.feature_registry(feature_name, feature_view, dtype, description, source) VALUES
 ('log_n_words','text_features','real','ln(1 + number of words)','enriched.posts.n_words'),
 ('avg_word_len','text_features','real','Average word length in characters','text'),
 ('type_token_ratio','text_features','real','Unique words / all words (lexical diversity)','text'),
 ('upper_ratio','text_features','real','Share of upper-case letters in the raw text','text'),
 ('first_person_sg_ratio','text_features','real','Share of first-person singular pronouns (I, me, my...)','text'),
 ('negation_ratio','text_features','real','Share of negations (not, never, can''t...)','text'),
 ('absolutist_ratio','text_features','real','Share of absolutist words (always, nothing, completely...)','text'),
 ('neg_emotion_ratio','text_features','real','Share of negative-emotion words','text'),
 ('pos_emotion_ratio','text_features','real','Share of positive-emotion words','text'),
 ('has_suicidal_kw','text_features','real','1 if a suicidal-ideation key phrase is present','text'),
 ('lex_depression','text_features','real','Share of tokens in the NIMH/MedlinePlus-scraped depression lexicon','web scraping'),
 ('lex_anxiety','text_features','real','Share of tokens in the NIMH/MedlinePlus-scraped anxiety lexicon','web scraping'),
 ('lex_suicidal','text_features','real','Share of tokens in the NIMH/MedlinePlus-scraped suicide lexicon','web scraping')
ON CONFLICT (feature_name) DO UPDATE SET description = EXCLUDED.description, source = EXCLUDED.source;
