import numpy as np
import pandas as pd

from src.models import routing


def test_select_threshold_respects_max_share():
    rng = np.random.default_rng(0)
    p_dis = rng.uniform(size=1000)
    p_sui = rng.uniform(size=1000)
    t = routing.select_threshold(p_dis, p_sui, disorder_threshold=0.25, max_share=0.30)
    share = ((p_dis >= 0.25) & (p_sui >= t)).mean()
    assert share <= 0.30
    # the next lower grid value would already exceed the limit -> highest possible recall
    lower = routing.GRID[routing.GRID < t]
    if len(lower):
        assert ((p_dis >= 0.25) & (p_sui >= lower[-1])).mean() > 0.30


def test_evaluate_rule():
    labels = pd.Series(["Suicidal", "Suicidal", "Depression", "Normal"])
    m = routing.evaluate_rule(labels, np.array([True, False, True, False]))
    assert m == {"recall_suicidal": 0.5, "precision_suicidal": 0.5, "priority_share": 0.5, "normal_in_priority": 0.0}


def test_keyword_fallback_rule():
    assert routing.keyword_priority("I want to kill myself")
    assert not routing.keyword_priority("nice weather")
