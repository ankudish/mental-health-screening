"""Text cleaning: the single source of truth used by the ETL *and* by online inference
(API / Kafka consumer), so there is no training/serving skew."""
from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd

LABELS = ("Normal", "Depression", "Suicidal", "Anxiety")
MAX_WORDS = 600          # texts longer than this are truncated (length outliers)
MIN_ALPHA_TOKENS = 1     # texts without a single alphabetic token are dropped

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_MENTION_RE = re.compile(r"(?<!\w)@\w+")
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_CTRL_RE = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f-\u009f​-‏﻿]")
_WS_RE = re.compile(r"\s+")
_ALPHA_TOKEN_RE = re.compile(r"[a-z]{2,}|\b[ai]\b")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def clean_text(text: object, max_words: int = MAX_WORDS) -> str:
    """Normalise one text. Returns '' for missing input."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = unicodedata.normalize("NFKC", s).translate(_QUOTES)
    s = _CTRL_RE.sub(" ", s)
    s = s.lower()
    s = _URL_RE.sub(" url ", s)
    s = _EMAIL_RE.sub(" email ", s)
    s = _MENTION_RE.sub(" user ", s)
    s = _REPEAT_RE.sub(r"\1\1\1", s)       # "sooooo" -> "sooo"
    s = _WS_RE.sub(" ", s).strip()
    words = s.split(" ")
    if max_words and len(words) > max_words:
        s = " ".join(words[:max_words])
    return s


def is_informative(clean: str) -> bool:
    return len(_ALPHA_TOKEN_RE.findall(clean)) >= MIN_ALPHA_TOKENS


def normalize_label(label: object) -> str | None:
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    lab = str(label).strip().lower()
    for canonical in LABELS:
        if lab == canonical.lower():
            return canonical
    return None


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw dataframe with columns [raw_id, dataset, text, status].

    Steps: missing values -> cleaning -> uninformative texts -> label normalisation ->
    exact duplicates (on cleaned text) incl. conflicting labels -> length outliers flag.
    Returns cleaned frame and a report with counts for every step.
    """
    report: dict[str, int] = {"input_rows": int(len(df))}
    out = df.copy()
    out["label"] = out["status"].map(normalize_label)
    miss_text = out["text"].isna() | (out["text"].astype(str).str.strip() == "")
    miss_label = out["label"].isna()
    report["dropped_missing_text"] = int(miss_text.sum())
    report["dropped_missing_or_unknown_label"] = int((~miss_text & miss_label).sum())
    out = out[~miss_text & ~miss_label].copy()

    out["n_words_raw"] = out["text"].astype(str).str.split().str.len()
    out["was_truncated"] = out["n_words_raw"] > MAX_WORDS
    report["truncated_long_texts"] = int(out["was_truncated"].sum())
    out["text_clean"] = out["text"].map(clean_text)

    informative = out["text_clean"].map(is_informative)
    report["dropped_uninformative"] = int((~informative).sum())
    out = out[informative].copy()

    # duplicates: same cleaned text inside the same dataset
    grp = out.groupby(["dataset", "text_clean"])["label"]
    n_labels = grp.transform("nunique")
    conflicting = n_labels > 1
    report["dropped_conflicting_label_duplicates"] = int(conflicting.sum())
    out = out[~conflicting].copy()
    out["n_duplicates"] = out.groupby(["dataset", "text_clean"])["raw_id"].transform("size")
    before = len(out)
    out = out.sort_values("raw_id").drop_duplicates(["dataset", "text_clean"], keep="first")
    report["dropped_exact_duplicates"] = int(before - len(out))

    out["is_disorder"] = (out["label"] != "Normal").astype("int16")
    report["output_rows"] = int(len(out))
    cols = ["raw_id", "dataset", "text", "text_clean", "label", "is_disorder", "n_duplicates", "was_truncated"]
    return out[cols].rename(columns={"raw_id": "post_id"}).reset_index(drop=True), report


def remove_cross_dataset_leakage(df: pd.DataFrame, holdout: str = "combined_test") -> tuple[pd.DataFrame, int]:
    """Drop training-pool rows whose cleaned text also appears in the external hold-out set."""
    hold_texts = set(df.loc[df["dataset"] == holdout, "text_clean"])
    leak = (df["dataset"] != holdout) & df["text_clean"].isin(hold_texts)
    return df[~leak].reset_index(drop=True), int(leak.sum())
