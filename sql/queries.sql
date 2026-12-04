-- Useful analytical / data-quality queries

-- 1. Row counts per layer
SELECT * FROM monitoring.v_layer_counts;

-- 2. Class balance per split
SELECT * FROM features.v_split_balance;

-- 3. Data quality: losses between raw and cleaned per dataset
SELECT r.dataset, count(*) AS raw_rows, count(c.post_id) AS cleaned_rows,
       count(*) - count(c.post_id) AS dropped
FROM raw.mental_health_posts r LEFT JOIN cleaned.posts c ON c.post_id = r.raw_id
GROUP BY r.dataset;

-- 4. Mean psycholinguistic features per class
SELECT c.label, count(*) AS n,
       round(avg(e.n_words)::numeric, 1)               AS avg_words,
       round(avg(e.first_person_sg_ratio)::numeric, 4) AS fp_sg,
       round(avg(e.absolutist_ratio)::numeric, 4)      AS absolutist,
       round(avg(e.neg_emotion_ratio)::numeric, 4)     AS neg_emo,
       round(avg(e.lex_suicidal)::numeric, 4)          AS lex_suicidal
FROM cleaned.posts c JOIN enriched.posts e USING (post_id)
GROUP BY c.label ORDER BY c.label;

-- 5. Length outliers per class
SELECT c.label, sum(e.is_length_outlier::int) AS outliers, count(*) AS n
FROM cleaned.posts c JOIN enriched.posts e USING (post_id) GROUP BY c.label;

-- 6. Feature store: backfill whole 2024 history month by month
SELECT * FROM feature_store.backfill_range_monthly('2024-01-01', '2025-01-01');

-- 7. Point-in-time lookup
SELECT * FROM feature_store.get_features_as_of(42, now());

-- 8. Online monitoring: daily positive rate and latency of production predictions
SELECT date_trunc('hour', created_at) AS hour, source, count(*) AS n,
       round(avg(is_disorder_pred)::numeric, 3) AS positive_rate,
       round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 1) AS p95_latency_ms
FROM ml.predictions GROUP BY 1, 2 ORDER BY 1 DESC;

-- 9. Live quality where ground truth is known (Kafka replay of labelled data)
SELECT model_version,
       sum((is_disorder_pred = 1 AND true_label <> 'Normal')::int)::float
         / NULLIF(sum((true_label <> 'Normal')::int), 0) AS recall,
       sum((is_disorder_pred = 1 AND true_label = 'Normal')::int)::float
         / NULLIF(sum((true_label = 'Normal')::int), 0) AS fpr
FROM ml.predictions WHERE true_label IS NOT NULL GROUP BY model_version;
