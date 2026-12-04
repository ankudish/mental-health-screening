"""Hand-crafted psycholinguistic features computed from a text.

Used by the ETL (enriched layer), by the feature store and by online inference."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

_TOKEN_RE = re.compile(r"[a-z']+")
_SENT_RE = re.compile(r"[.!?]+")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)

FIRST_PERSON_SG = {"i", "me", "my", "mine", "myself", "i'm", "im", "i've", "ive", "i'd", "i'll"}
FIRST_PERSON_PL = {"we", "us", "our", "ours", "ourselves", "we're", "we've"}
SECOND_THIRD = {"you", "your", "yours", "he", "she", "they", "them", "his", "her", "their"}
NEGATIONS = {"no", "not", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor",
             "don't", "dont", "can't", "cant", "won't", "wont", "isn't", "didn't", "doesn't",
             "couldn't", "wouldn't", "shouldn't", "aren't", "wasn't", "haven't"}
# Al-Mosaiwi & Johnstone (2018): absolutist words are markers of depression/suicidal ideation
ABSOLUTIST = {"absolutely", "all", "always", "complete", "completely", "constant", "constantly",
              "definitely", "entire", "ever", "every", "everyone", "everything", "full", "must",
              "never", "nothing", "totally", "whole"}
NEGATIVE_EMO = {"sad", "alone", "lonely", "hate", "hurt", "pain", "cry", "crying", "tired",
                "worthless", "hopeless", "empty", "scared", "afraid", "fear", "worried", "worry",
                "anxious", "panic", "nervous", "depressed", "miserable", "guilt", "ashamed",
                "angry", "useless", "broken", "numb", "exhausted", "suffer", "suffering"}
POSITIVE_EMO = {"happy", "love", "good", "great", "glad", "excited", "fun", "enjoy", "nice",
                "thanks", "thank", "awesome", "proud", "calm", "relaxed", "hope", "hopeful",
                "beautiful", "lol", "haha", "best", "smile"}
SUICIDAL_KW = {"suicide", "suicidal", "kill myself", "end my life", "want to die", "die",
               "overdose", "no reason to live", "better off dead", "self harm", "cut myself"}
_SUICIDAL_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(SUICIDAL_KW, key=len, reverse=True)) + r")\b")

NUMERIC_FEATURES = [
    "n_chars", "n_words", "n_sentences", "avg_word_len", "type_token_ratio", "upper_ratio",
    "exclaim_count", "question_count", "url_count",
    "first_person_sg_ratio", "first_person_pl_ratio", "other_person_ratio", "negation_ratio",
    "absolutist_ratio", "neg_emotion_ratio", "pos_emotion_ratio", "has_suicidal_kw",
]


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _ratio(tokens: list[str], vocab: set[str]) -> float:
    return sum(t in vocab for t in tokens) / len(tokens) if tokens else 0.0


def compute_features(raw_text: str, clean_text: str | None = None) -> dict[str, float]:
    """Features for one document. raw_text is used for case/URL features, clean_text for the rest."""
    raw_text = raw_text or ""
    clean = clean_text if clean_text is not None else raw_text.lower()
    tokens = tokenize(clean)
    n_words = len(tokens)
    letters = [c for c in raw_text if c.isalpha()]
    feats = {
        "n_chars": float(len(clean)),
        "n_words": float(n_words),
        "n_sentences": float(max(1, len([s for s in _SENT_RE.split(clean) if s.strip()]))),
        "avg_word_len": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "type_token_ratio": len(set(tokens)) / n_words if n_words else 0.0,
        "upper_ratio": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "exclaim_count": float(clean.count("!")),
        "question_count": float(clean.count("?")),
        "url_count": float(len(_URL_RE.findall(raw_text))),
        "first_person_sg_ratio": _ratio(tokens, FIRST_PERSON_SG),
        "first_person_pl_ratio": _ratio(tokens, FIRST_PERSON_PL),
        "other_person_ratio": _ratio(tokens, SECOND_THIRD),
        "negation_ratio": _ratio(tokens, NEGATIONS),
        "absolutist_ratio": _ratio(tokens, ABSOLUTIST),
        "neg_emotion_ratio": _ratio(tokens, NEGATIVE_EMO),
        "pos_emotion_ratio": _ratio(tokens, POSITIVE_EMO),
        "has_suicidal_kw": float(bool(_SUICIDAL_RE.search(clean))),
    }
    return feats


def compute_features_frame(raw_texts: Iterable[str], clean_texts: Iterable[str]) -> pd.DataFrame:
    rows = [compute_features(r, c) for r, c in zip(raw_texts, clean_texts)]
    return pd.DataFrame(rows, columns=NUMERIC_FEATURES)
