import numpy as np
import pandas as pd

from src.monitoring.drift import drift_report, psi, status_of
from src.monitoring.prediction_store import PredictionWriter


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) < 1e-6
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.25
    assert psi(np.zeros(10), np.ones(10)) == 0.0  # constant reference


def test_status_and_report():
    assert status_of(0.05) == "ok" and status_of(0.2) == "warning" and status_of(0.5) == "alert"
    ref = pd.DataFrame({"f": np.arange(100.0)})
    rep = drift_report(ref, pd.DataFrame({"f": np.arange(100.0) + 80}), features=["f"])
    assert rep.loc[0, "status"] == "alert"


def test_writer_empty_batch_does_not_touch_db():
    assert PredictionWriter(engine=None).write_many([]) == 0
