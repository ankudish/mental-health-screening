"""Enrichment: hand-crafted + lexicon (web-scraped) features for a cleaned dataframe."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.lexicon import LEXICON_FEATURES, lexicon_scores, load_lexicon
from src.features.text_features import NUMERIC_FEATURES, compute_features, tokenize

ENRICHED_FEATURES = NUMERIC_FEATURES + LEXICON_FEATURES

# features finally selected for the FEATURES layer / model (see notebooks/01 + EDA report)
MODEL_NUMERIC_FEATURES = [
    "log_n_words", "avg_word_len", "type_token_ratio", "upper_ratio",
    "first_person_sg_ratio", "negation_ratio", "absolutist_ratio",
    "neg_emotion_ratio", "pos_emotion_ratio", "has_suicidal_kw",
    "lex_depression", "lex_anxiety", "lex_suicidal",
]


def enrich_one(raw_text: str, clean_text: str, lexicon=None) -> dict[str, float]:
    feats = compute_features(raw_text, clean_text)
    feats.update(lexicon_scores(tokenize(clean_text), lexicon))
    return feats


def enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    """df must contain post_id, text, text_clean. Returns post_id + ENRICHED_FEATURES + outlier flag."""
    lex = load_lexicon()
    rows = [enrich_one(r, c, lex) for r, c in zip(df["text"], df["text_clean"])]
    out = pd.DataFrame(rows, columns=ENRICHED_FEATURES)
    out.insert(0, "post_id", df["post_id"].values)
    out["is_length_outlier"] = iqr_outlier_flag(np.log1p(out["n_words"]))
    return out


def iqr_outlier_flag(x: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


def model_features_from_enriched(feats: dict[str, float]) -> dict[str, float]:
    """Map enriched features of one text to the model's numeric feature vector (online path)."""
    out = dict(feats)
    out["log_n_words"] = float(np.log1p(feats["n_words"]))
    return {k: float(out[k]) for k in MODEL_NUMERIC_FEATURES}
