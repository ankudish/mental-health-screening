"""Exploratory data analysis. Produces figures in docs/figures and reports/eda_summary.json.

Run:  python -m src.data.eda"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

from src.config import FIGURES_DIR, REPORTS_DIR
from src.db import get_engine
from src.features.build import ENRICHED_FEATURES
from src.features.lexicon import _STOP
from src.utils import plotting
from src.utils.plotting import ORDER, PALETTE, plt, save

_WORD = re.compile(r"[a-z']{3,}")
EXTRA_STOP = {"i'm", "don't", "it's", "can't", "i've", "that's", "just", "get", "really", "feel", "know",
              "want", "even", "like", "would", "could", "much", "don", "url", "user", "going", "think"}


def load_frames(engine=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    engine = engine or get_engine()
    raw = pd.read_sql("SELECT raw_id, dataset, text, status FROM raw.mental_health_posts", engine)
    df = pd.read_sql("""SELECT c.post_id, c.dataset, c.label, c.is_disorder, c.text_clean, c.was_truncated,
                               e.* FROM cleaned.posts c JOIN enriched.posts e USING (post_id)""", engine)
    df = df.loc[:, ~df.columns.duplicated()]
    return raw, df


def structure_summary(raw: pd.DataFrame) -> dict:
    lens = raw["text"].fillna("").str.split().str.len()
    return {
        "shape": list(raw.shape),
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "missing": raw.isna().sum().to_dict(),
        "duplicated_texts": int(raw.duplicated(["dataset", "text"]).sum()),
        "status_counts": raw.groupby("dataset")["status"].value_counts().unstack(0).fillna(0).astype(int).to_dict(),
        "words_describe": lens.describe().round(2).to_dict(),
        "words_iqr": words_iqr(lens),
    }


def words_iqr(lens: pd.Series) -> dict:
    """Tukey's rule on raw word counts: texts above Q3 + 1.5*IQR are length outliers."""
    q1, q3 = lens.quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    return {"q1": float(q1), "q3": float(q3), "upper_fence": float(upper), "n_above": int((lens > upper).sum())}


def class_balance(df: pd.DataFrame) -> dict:
    out = {}
    for ds, g in df.groupby("dataset"):
        vc = g["label"].value_counts()
        out[ds] = {"counts": vc.to_dict(), "share": (vc / vc.sum()).round(4).to_dict(),
                   "disorder_share": round(float(g["is_disorder"].mean()), 4),
                   "imbalance_ratio_max_min": round(float(vc.max() / vc.min()), 2)}
    return out


def fig_class_balance(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, ds in zip(axes, ["unbalanced", "combined_test"]):
        vc = df[df.dataset == ds]["label"].value_counts().reindex(ORDER)
        ax.bar(vc.index, vc.values, color=[PALETTE[k] for k in vc.index])
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v}\n{v / vc.sum():.0%}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{ds}: n={vc.sum()}")
        ax.set_ylim(0, vc.max() * 1.25)
    save(fig, FIGURES_DIR / "eda_class_balance.png")


def fig_lengths(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for lab in ORDER:
        x = np.log10(1 + df.loc[df.label == lab, "n_words"])
        axes[0].hist(x, bins=60, alpha=0.55, label=lab, color=PALETTE[lab], density=True)
    axes[0].set_xlabel("log10(1 + words)"); axes[0].set_title("Text length by class"); axes[0].legend()
    data = [np.log1p(df.loc[df.label == lab, "n_words"]) for lab in ORDER]
    axes[1].boxplot(data, labels=ORDER, showfliers=True, flierprops={"markersize": 2, "alpha": 0.3})
    axes[1].set_ylabel("log(1 + words)"); axes[1].set_title("Outliers (IQR on log-length)")
    save(fig, FIGURES_DIR / "eda_text_length.png")


def fig_correlations(df) -> dict:
    cols = [c for c in ENRICHED_FEATURES if df[c].std() > 0] + ["is_disorder"]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Spearman correlation of engineered features"); ax.grid(False)
    save(fig, FIGURES_DIR / "eda_correlations.png")
    target_corr = corr["is_disorder"].drop("is_disorder").sort_values(key=np.abs, ascending=False)
    high_pairs = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(cols[:-1]) for b in cols[i + 1:-1]
                  if abs(corr.loc[a, b]) > 0.8]
    return {"target_spearman": target_corr.round(4).to_dict(), "highly_correlated_pairs": high_pairs}


def fig_feature_by_class(df):
    feats = ["first_person_sg_ratio", "absolutist_ratio", "neg_emotion_ratio", "pos_emotion_ratio",
             "negation_ratio", "lex_suicidal"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, f in zip(axes.ravel(), feats):
        m = df.groupby("label")[f].mean().reindex(ORDER)
        ax.bar(m.index, m.values, color=[PALETTE[k] for k in m.index]); ax.set_title(f)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Mean psycholinguistic features and lex_suicidal (lexicon) by class", fontweight="bold")
    save(fig, FIGURES_DIR / "eda_features_by_class.png")


def top_words(df, k: int = 15) -> dict:
    stop = _STOP | EXTRA_STOP
    out = {}
    for lab in ORDER:
        cnt = Counter(w for t in df.loc[df.label == lab, "text_clean"] for w in _WORD.findall(t) if w not in stop)
        out[lab] = [w for w, _ in cnt.most_common(k)]
    return out


def numeric_stats(df) -> dict:
    desc = df[ENRICHED_FEATURES].describe().T.round(4)
    desc["skew"] = df[ENRICHED_FEATURES].skew().round(3)
    return desc.to_dict(orient="index")


def outlier_stats(df) -> dict:
    res = {}
    for f in ["n_words", "n_chars", "exclaim_count", "upper_ratio"]:
        x = np.log1p(df[f]) if f in ("n_words", "n_chars", "exclaim_count") else df[f]
        q1, q3 = x.quantile([0.25, 0.75]); iqr = q3 - q1
        res[f] = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    res["truncated_over_600_words"] = int(df["was_truncated"].sum())
    return res


def class_tests(df) -> dict:
    """Kruskal-Wallis across classes for each feature (are distributions different?)."""
    out = {}
    for f in ENRICHED_FEATURES:
        groups = [df.loc[df.label == lab, f].values for lab in ORDER]
        if np.ptp(np.concatenate(groups)) == 0:
            continue
        h, p = stats.kruskal(*groups)
        out[f] = {"H": round(float(h), 1), "p_value": float(p)}
    return out


def run() -> dict:
    plotting.setup()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw, df = load_frames()
    summary = {
        "structure": structure_summary(raw),
        "class_balance": class_balance(df),
        "numeric_stats": numeric_stats(df),
        "outliers": outlier_stats(df),
        "correlations": fig_correlations(df),
        "kruskal_by_class": class_tests(df),
        "top_words": top_words(df),
        "categorical": {"has_suicidal_kw_by_label": pd.crosstab(df.label, df.has_suicidal_kw, normalize="index")
                        .round(3).to_dict()},
    }
    fig_class_balance(df); fig_lengths(df); fig_feature_by_class(df)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: s[k] for k in ("class_balance", "outliers", "top_words")}, indent=1))
    print(json.dumps(s["correlations"], indent=1))
