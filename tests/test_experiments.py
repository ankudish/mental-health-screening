import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.experiments.ab_test import assign_arm, sample_size, simulate
from src.experiments.hypotheses import paired_bootstrap_diff


def test_assign_arm_is_sticky_and_balanced():
    assert assign_arm(123) == assign_arm(123)
    arms = [assign_arm(i) for i in range(4000)]
    assert 0.45 < arms.count("B") / len(arms) < 0.55


def test_sample_size_grows_for_smaller_effect():
    small, big = sample_size(0.90, 0.01, 0.6), sample_size(0.90, 0.03, 0.6)
    assert small["positives_per_arm"] > big["positives_per_arm"] > 0
    assert big["texts_per_arm"] >= big["positives_per_arm"]


def test_simulate_structure():
    rng = np.random.default_rng(1)
    n = 2000
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"post_id": range(n), "is_disorder": y,
                       "score_baseline": np.clip(y * 0.5 + rng.normal(0.25, 0.2, n), 0, 1),
                       "score_final": np.clip(y * 0.6 + rng.normal(0.2, 0.15, n), 0, 1)})
    res = simulate(df, 0.5, 0.5)
    assert {"A", "B", "recall_test", "fpr_noninferiority"} <= set(res)
    assert res["A"]["n"] + res["B"]["n"] == n


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1500)
    weak = y * 0.2 + rng.normal(0, 0.3, 1500)
    strong = y * 1.0 + rng.normal(0, 0.3, 1500)
    res = paired_bootstrap_diff(y, weak, strong, roc_auc_score, n_boot=200)
    assert res["diff"] > 0 and res["ci95"][0] > 0
