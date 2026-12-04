import numpy as np
import pandas as pd

from src.data.load_raw import read_source
from src.features.build import MODEL_NUMERIC_FEATURES
from src.models import pipelines as pl


def test_read_source_external_file():
    df = read_source("combined_test")
    assert list(df.columns) == ["dataset", "source_file", "source_row_id", "text", "status", "row_hash"]
    assert len(df) == 992 and df["source_row_id"].is_unique and df["row_hash"].str.len().eq(32).all()


def test_all_pipelines_fit_on_tiny_data():
    rng = np.random.default_rng(0)
    texts = ["i feel sad and alone", "great day with friends", "i panic all the time", "nice lunch today"] * 30
    df = pd.DataFrame({"text_clean": texts, **{f: rng.random(len(texts)) for f in MODEL_NUMERIC_FEATURES}})
    y = np.array([1, 0, 1, 0] * 30)
    for name, factory in {**pl.MODEL_FACTORIES, "baseline": pl.baseline_logreg}.items():
        model = factory()
        if name == "mlp":
            model.set_params(svd__n_components=5, clf__early_stopping=False, clf__max_iter=50)
        if name == "lightgbm":
            model.set_params(clf__n_estimators=10, clf__min_child_samples=2)
        model.set_params(features__tfidf__min_df=1, features__tfidf__max_df=1.0)
        model.fit(df, y)
        assert len(model.predict(df)) == len(df)
    assert set(pl.SEARCH_SPACES) == set(pl.MODEL_FACTORIES)
