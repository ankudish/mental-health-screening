import numpy as np
import pytest

from src.models.metrics import binary_report, bootstrap_ci, choose_threshold, fpr_at_recall, fpr_score


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 2000), 0, 1)
    return y, s


def test_fpr_score():
    assert fpr_score([0, 0, 1, 1], [1, 0, 1, 0]) == 0.5
    assert fpr_score([1, 1], [1, 1]) == 0.0


def test_binary_report(data):
    y, s = data
    r = binary_report(y, s, 0.5)
    assert r["tp"] + r["fn"] == y.sum()
    assert 0.9 < r["roc_auc"] <= 1
    assert r["meets_requirements"] == (r["recall"] >= 0.85 and r["fpr"] < 0.15)


def test_choose_threshold_respects_budget(data):
    y, s = data
    op = choose_threshold(y, s)
    assert op["val_fpr"] <= 0.10 + 1e-9 and op["val_recall"] >= 0.85
    r = binary_report(y, s, op["threshold"])
    assert r["recall"] == pytest.approx(op["val_recall"])


def test_choose_threshold_fallback():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.9, 0.8, 0.1, 0.85, 0.7, 0.2])
    op = choose_threshold(y, s)
    assert op["rule"] in ("min FPR s.t. recall>=target", "default 0.5")


def test_fpr_at_recall(data):
    y, s = data
    assert 0 <= fpr_at_recall(y, s, 0.85) < 0.2
    assert fpr_at_recall(np.array([0, 1]), np.array([0.9, 0.1]), 1.0) == 1.0


def test_bootstrap_ci(data):
    y, s = data
    pred = (s > 0.5).astype(int)
    v, lo, hi = bootstrap_ci(y, pred, fpr_score, n_boot=200)
    assert lo <= v <= hi
