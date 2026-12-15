"""A/B test design for model validation + offline (replay) simulation.

Design
------
* Control  (A): baseline v0 - TF-IDF + Logistic Regression, default params, threshold from val.
* Treatment(B): final model v2 (one 4-class LightGBM).
* Unit of randomisation: patient (entity_id) -> deterministic hash bucket, 50/50, sticky.
* Data source: the live Kafka stream `anamnesis.incoming.*` (intake questionnaires / chat anamnesis),
  ground truth = clinician's confirmed diagnosis written back to ml.predictions.true_label.
* Primary metric: Recall (sensitivity) on confirmed cases -> two-proportion z-test, one-sided, alpha=0.05.
* Guardrails: FPR must stay < 0.15 (non-inferiority margin 0.02), p95 latency < 300 ms, error rate < 1%.
* Sample size: power analysis below (power 0.8).

Run:  python -m src.experiments.ab_test"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from src.config import REPORTS_DIR
from src.models.metrics import choose_threshold

EXP = REPORTS_DIR / "experiments"


def assign_arm(entity_id, salt: str = "ab-v0-vs-v1") -> str:
    h = int(hashlib.sha256(f"{salt}:{entity_id}".encode()).hexdigest(), 16)
    return "B" if h % 100 < 50 else "A"


def sample_size(p_control: float, mde: float, prevalence: float, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Positives per arm needed to detect +mde in recall; converted to total texts via prevalence."""
    es = proportion_effectsize(min(p_control + mde, 0.999), p_control)
    n_pos = NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power, alternative="larger")
    return {"p_control": p_control, "mde": mde, "alpha": alpha, "power": power,
            "positives_per_arm": int(np.ceil(n_pos)), "texts_per_arm": int(np.ceil(n_pos / prevalence))}


def simulate(scores: pd.DataFrame, thr_a: float, thr_b: float) -> dict:
    df = scores.copy()
    df["arm"] = df["post_id"].map(assign_arm)
    df["pred"] = np.where(df.arm == "A", df.score_baseline >= thr_a, df.score_final >= thr_b).astype(int)
    out = {}
    for arm, g in df.groupby("arm"):
        pos, neg = g[g.is_disorder == 1], g[g.is_disorder == 0]
        out[arm] = {"n": len(g), "positives": len(pos), "tp": int(pos.pred.sum()), "recall": float(pos.pred.mean()),
                    "fp": int(neg.pred.sum()), "negatives": len(neg), "fpr": float(neg.pred.mean())}
    z, p = proportions_ztest([out["B"]["tp"], out["A"]["tp"]], [out["B"]["positives"], out["A"]["positives"]],
                             alternative="larger")
    zf, pf = proportions_ztest([out["B"]["fp"], out["A"]["fp"]], [out["B"]["negatives"], out["A"]["negatives"]],
                               value=0.02, alternative="smaller")  # non-inferiority on FPR (margin 2 pp)
    out["recall_test"] = {"z": float(z), "p_value": float(p), "significant": bool(p < 0.05)}
    out["fpr_noninferiority"] = {"z": float(zf), "p_value": float(pf), "non_inferior": bool(pf < 0.05)}
    return out


def run() -> dict:
    val = pd.read_csv(EXP / "val_scores.csv")
    final = json.loads((EXP / "final.json").read_text())
    base = json.loads((EXP / "baseline.json").read_text())
    thr_a, thr_b = base["operating_point"]["threshold"], final["operating_point"]["threshold"]
    test = pd.read_csv(EXP / "test_scores.csv")
    prevalence = float(test.is_disorder.mean())
    res = {
        "design": {"control": "baseline v0 (TF-IDF+LogReg, default)", "treatment": f"final v2 ({final['selected']})",
                   "split": "50/50 by sha256(entity_id) - sticky per patient",
                   "primary_metric": "recall on clinician-confirmed cases", "guardrails":
                       ["FPR < 0.15 (non-inferiority margin 0.02)", "p95 latency < 300 ms", "5xx rate < 1%"],
                   "data_source": "Kafka anamnesis.incoming.* + ml.predictions.true_label (clinician feedback)"},
        "sample_size": [sample_size(base["test"]["recall"], m, prevalence) for m in (0.01, 0.02, 0.03)],
        "offline_simulation_test": simulate(test, thr_a, thr_b),
        "offline_simulation_external": simulate(pd.read_csv(EXP / "external_scores.csv"), thr_a, thr_b),
    }
    (REPORTS_DIR / "ab_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
