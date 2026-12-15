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


def _tiny_multiclass():
    rng = np.random.default_rng(0)
    texts = ["i feel sad and alone", "great day with friends", "i panic all the time", "i want to end it all"] * 30
    df = pd.DataFrame({"text_clean": texts, **{f: rng.random(len(texts)) for f in MODEL_NUMERIC_FEATURES}})
    y = np.array(["Depression", "Normal", "Anxiety", "Suicidal"] * 30)
    model = pl.lightgbm_multiclass(n_estimators=10)
    model.set_params(clf__min_child_samples=2, features__tfidf__min_df=1, features__tfidf__max_df=1.0)
    return model.fit(df, y), df, y


def test_final_model_disorder_score_is_one_minus_p_normal():
    from src.models.train import predicted_labels, scores_of
    model, df, y = _tiny_multiclass()
    proba = model.predict_proba(df)
    normal = list(model.classes_).index("Normal")
    s = scores_of(model, df.assign(label=y))
    assert np.allclose(s, 1 - proba[:, normal])
    labels = predicted_labels(model, df, threshold=0.5)
    assert set(labels[s < 0.5]) <= {"Normal"} and "Normal" not in set(labels[s >= 0.5])


def test_disorder_contributions_mirror_the_normal_class():
    from src.models.predictor import disorder_contributions
    model, df, _ = _tiny_multiclass()
    ct, clf = model.named_steps["features"], model.named_steps["clf"]
    xt = ct.transform(df.iloc[:2])
    normal = list(clf.classes_).index("Normal")
    contrib = disorder_contributions(clf, xt, normal)
    assert contrib.shape == (2, xt.shape[1])
    raw = clf.predict(xt, pred_contrib=True)
    raw = raw[normal] if isinstance(raw, list) else raw
    raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
    width = xt.shape[1] + 1
    normal_raw = raw if raw.shape[1] == width else raw[:, normal * width:(normal + 1) * width]
    assert np.allclose(contrib, -normal_raw[:, :-1])


def test_class_booster_gives_the_same_shap_as_the_full_model():
    from src.models.predictor import class_booster, disorder_contributions
    model, df, _ = _tiny_multiclass()
    ct, clf = model.named_steps["features"], model.named_steps["clf"]
    xt = ct.transform(df.iloc[:5])
    normal = list(clf.classes_).index("Normal")
    dense = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
    fast = -class_booster(clf, normal).predict(dense, pred_contrib=True)[:, :-1]
    assert np.allclose(fast, disorder_contributions(clf, xt, normal))
