import json

import numpy as np
import pandas as pd
import pytest

from src.features import lexicon
from src.features.build import (MODEL_NUMERIC_FEATURES, enrich_frame, enrich_one, iqr_outlier_flag,
                                model_features_from_enriched)
from src.features.text_features import NUMERIC_FEATURES, compute_features, compute_features_frame, tokenize


def test_tokenize():
    assert tokenize("I'm NOT ok!") == ["i'm", "not", "ok"]


def test_compute_features_values():
    f = compute_features("I always feel ALONE, I want to die!! http://x.y", None)
    assert set(f) == set(NUMERIC_FEATURES)
    assert f["has_suicidal_kw"] == 1.0
    assert f["url_count"] == 1.0
    assert f["exclaim_count"] == 2.0
    assert f["first_person_sg_ratio"] > 0.1
    assert f["absolutist_ratio"] > 0
    assert 0 < f["upper_ratio"] < 1


def test_suicidal_keyword_word_boundary():
    assert compute_features("I studied my diet", None)["has_suicidal_kw"] == 0.0


def test_empty_text():
    f = compute_features("", "")
    assert f["n_words"] == 0 and f["type_token_ratio"] == 0


def test_frame():
    df = compute_features_frame(["a b", "I am"], ["a b", "i am"])
    assert list(df.columns) == NUMERIC_FEATURES and len(df) == 2


def test_build_lexicon_prefers_specific_terms():
    texts = {"depression": "sadness sadness sadness mood mood mood sleep sleep sleep",
             "anxiety": "panic panic panic worry worry worry sleep sleep sleep"}
    lex = lexicon.build_lexicon(texts, top_k=2)
    assert "sadness" in lex["depression"] and "panic" in lex["anxiety"]
    assert "sleep" not in lex["depression"][:1]


def test_lexicon_scores():
    lex = {"depression": frozenset({"sad"}), "anxiety": frozenset({"panic"})}
    s = lexicon.lexicon_scores(["sad", "sad", "panic", "ok"], lex)
    assert s == {"lex_depression": 0.5, "lex_anxiety": 0.25}
    assert lexicon.lexicon_scores([], lex)["lex_depression"] == 0.0


def test_scrape_and_save_with_mocked_http(tmp_path, monkeypatch):
    html = "<html><div id='mw-content-text'><p>panic attack fear panic fear heart</p><sup>1</sup></div></html>"

    class Resp:
        text = html

        def raise_for_status(self):
            pass

    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    assert "panic" in lexicon.fetch_article_text("http://example")
    path = tmp_path / "lex.json"
    payload = lexicon.scrape_and_save(path)
    assert path.exists() and set(payload["lexicon"]) == set(lexicon.SOURCES)
    assert json.loads(path.read_text())["sources"]


def test_enrich_and_model_features():
    feats = enrich_one("I feel depressed and panic", "i feel depressed and panic")
    num = model_features_from_enriched(feats)
    assert list(num) == MODEL_NUMERIC_FEATURES
    assert num["log_n_words"] == pytest.approx(np.log1p(5))
    df = enrich_frame(pd.DataFrame({"post_id": [1, 2], "text": ["a b c", "x"], "text_clean": ["a b c", "x"]}))
    assert {"post_id", "lex_suicidal", "is_length_outlier"} <= set(df.columns)


def test_iqr_outlier_flag():
    x = pd.Series([1, 1, 1, 1, 1, 2, 2, 100])
    assert iqr_outlier_flag(x).tolist()[-1] is True or iqr_outlier_flag(x).iloc[-1]
