"""Global interpretability of the final model: mean |TreeSHAP| per feature on a sample of the test split.

The API returns the same per-feature contributions for every single prediction (top-5); this script averages
their absolute values to show what drives the model overall.

Writes reports/experiments/shap_global.json and docs/figures/final_shap_global.png.
Run:  python -m src.experiments.shap_global [--n 3000]"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import FIGURES_DIR, REPORTS_DIR, get_settings  # noqa: E402
from src.models.train import X, load_splits  # noqa: E402

TOP = 15


def global_shap(n: int = 3000, seed: int = 42) -> dict:
    bundle = joblib.load(get_settings().model_dir / "disorder_classifier.joblib")
    ct, clf = bundle["pipeline"].named_steps["features"], bundle["pipeline"].named_steps["clf"]
    test = load_splits()["test"]
    sample = test.sample(min(n, len(test)), random_state=seed)
    contrib = clf.predict(ct.transform(X(sample)), pred_contrib=True)
    if isinstance(contrib, list):
        contrib = contrib[0]
    if hasattr(contrib, "toarray"):
        contrib = contrib.toarray()
    imp = np.abs(np.asarray(contrib)[:, :-1]).mean(axis=0)  # last column is the bias term
    names = ct.get_feature_names_out()
    top = [{"feature": names[i].split("__", 1)[1], "kind": names[i].split("__", 1)[0],
            "mean_abs_shap": round(float(imp[i]), 4)} for i in np.argsort(-imp)[:TOP]]
    return {"model": bundle.get("version"), "split": "test", "n_rows": len(sample),
            "unit": "mean |TreeSHAP| (log-odds)", "top": top}


def plot(res: dict, path) -> None:
    top = res["top"][:12][::-1]
    labels = [r["feature"] if r["kind"] == "num" else f"«{r['feature']}»" for r in top]
    colors = ["#1A8C8C" if r["kind"] == "num" else "#6BAED6" for r in top]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(labels, [r["mean_abs_shap"] for r in top], color=colors)
    for i, r in enumerate(top):
        ax.text(r["mean_abs_shap"] + 0.01, i, f"{r['mean_abs_shap']:.2f}", va="center", fontsize=8)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("LightGBM: global feature importance (TreeSHAP, test)", fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1A8C8C", label="numeric features"), Patch(color="#6BAED6", label="TF-IDF terms")],
              loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=3000)
    res = global_shap(a.parse_args().n)
    (REPORTS_DIR / "experiments" / "shap_global.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                                   encoding="utf-8")
    plot(res, FIGURES_DIR / "final_shap_global.png")
    print("top-5:", [(r["feature"], r["mean_abs_shap"]) for r in res["top"][:5]])


if __name__ == "__main__":
    main()
