"""Model loading (with integrity check) and single-text inference used by API and Kafka consumer."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.cleaning import clean_text, is_informative
from src.features.build import enrich_one, model_features_from_enriched
from src.features.lexicon import lexicon_info, load_lexicon
from src.models.routing import DEFAULT_PRIORITY_THRESHOLD


class ModelIntegrityError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Prediction:
    disorder_probability: float
    is_disorder: bool
    risk_level: str
    suspected_condition: str
    condition_probabilities: dict[str, float]
    model_version: str
    threshold: float
    latency_ms: float
    features: dict[str, float]
    explanation: list[dict]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Predictor:
    def __init__(self, disorder_bundle: dict, condition_bundle: dict | None, card: dict | None = None):
        self.bundle = disorder_bundle
        self.pipeline = disorder_bundle["pipeline"]
        self.threshold = float(disorder_bundle["threshold"])
        self.version = disorder_bundle["version"]
        self.numeric_features = disorder_bundle["numeric_features"]
        self.condition = condition_bundle
        self.card = card or {}
        # Kafka priority routing: P(Suicidal) threshold selected on val (src.models.routing)
        self.priority_threshold = float(self.card.get("routing", {}).get("priority_threshold",
                                                                        DEFAULT_PRIORITY_THRESHOLD))
        self.lexicon = load_lexicon()
        try:
            names = self.pipeline.named_steps["features"].get_feature_names_out()
            self.feature_names = [n.split("__", 1)[1] if "__" in n else n for n in names]
        except Exception:  # pragma: no cover
            self.feature_names = None

    # ---------------- loading ----------------
    @classmethod
    def load(cls, model_dir: str | Path, verify: bool = True) -> "Predictor":
        model_dir = Path(model_dir)
        card_path = model_dir / "model_card.json"
        card = json.loads(card_path.read_text()) if card_path.exists() else {}
        if verify and card.get("artifacts"):
            for fname, expected in card["artifacts"].items():
                actual = _sha256(model_dir / fname)
                if actual != expected:
                    raise ModelIntegrityError(f"checksum mismatch for {fname}")
        if verify and card.get("lexicon"):  # lex_* features must be computed with the training lexicon
            current = lexicon_info()
            if current["sha256"] != card["lexicon"]["sha256"]:
                raise ModelIntegrityError(
                    f"model was trained with lexicon {card['lexicon']['version']}, but "
                    f"data/external holds {current['version']}: re-run ETL and retrain before serving")
        disorder = joblib.load(model_dir / "disorder_classifier.joblib")
        for key in ("pipeline", "threshold", "version", "numeric_features"):
            if key not in disorder:
                raise ModelIntegrityError(f"model bundle is missing '{key}'")
        cond_path = model_dir / "condition_classifier.joblib"
        condition = joblib.load(cond_path) if cond_path.exists() else None
        p = cls(disorder, condition, card)
        p.self_check()
        return p

    def self_check(self) -> None:
        """Smoke test after loading: model must return a valid probability."""
        prob = self.predict("I feel hopeless and I cannot sleep at night").disorder_probability
        if not 0.0 <= prob <= 1.0 or np.isnan(prob):
            raise ModelIntegrityError("self-check failed: invalid probability")

    # ---------------- inference ----------------
    def build_frame(self, text: str) -> tuple[pd.DataFrame, dict]:
        clean = clean_text(text)
        feats = enrich_one(text, clean, self.lexicon)
        num = model_features_from_enriched(feats)
        frame = pd.DataFrame([{"text_clean": clean, **num}])
        return frame, num

    def priority(self, text: str) -> dict:
        """Routing decision for an incoming text: urgent (priority topic) if the model sees a disorder signal
        and P(Suicidal) >= priority_threshold. Raises if the model cannot score the text."""
        pred = self.predict(text, explain=False)
        p_suicidal = pred.condition_probabilities.get("Suicidal")
        if p_suicidal is None:
            raise ModelIntegrityError("condition model with a 'Suicidal' class is required for routing")
        return {"priority": bool(pred.is_disorder and p_suicidal >= self.priority_threshold),
                "method": "model", "p_suicidal": round(float(p_suicidal), 4),
                "threshold": round(self.priority_threshold, 4), "model_version": self.version}

    def explain(self, frame: pd.DataFrame, top_k: int = 5) -> list[dict]:
        """Per-prediction explanation: the features that pushed the score most.

        LightGBM: exact TreeSHAP contributions (pred_contrib, log-odds units);
        linear models: coefficient x feature value."""
        if self.feature_names is None or "features" not in self.pipeline.named_steps:
            return []
        xt = self.pipeline.named_steps["features"].transform(frame)
        clf = self.pipeline.steps[-1][1]
        if hasattr(clf, "booster_"):
            raw = clf.predict(xt, pred_contrib=True)
            raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
            contrib = raw[0, :-1]
        elif hasattr(clf, "coef_"):
            contrib = np.asarray(xt.multiply(clf.coef_[0]).todense()).ravel() if hasattr(xt, "multiply") \
                else (xt * clf.coef_[0]).ravel()
        else:  # pragma: no cover
            return []
        idx = np.argsort(-np.abs(contrib))[:top_k]
        return [{"feature": self.feature_names[i], "contribution": round(float(contrib[i]), 4),
                 "direction": "disorder" if contrib[i] > 0 else "normal"} for i in idx if contrib[i] != 0]

    def predict(self, text: str, explain: bool = True) -> Prediction:
        t0 = time.perf_counter()
        frame, num = self.build_frame(text)
        if not is_informative(frame.at[0, "text_clean"]):
            raise ValueError("text has no informative tokens")
        prob = float(self.pipeline.predict_proba(frame)[0, 1])
        cond_probs: dict[str, float] = {}
        suspected = "Normal"
        if self.condition is not None:
            cp = self.condition["pipeline"].predict_proba(frame)[0]
            classes = list(self.condition["pipeline"].classes_)
            cond_probs = {c: round(float(p), 4) for c, p in zip(classes, cp)}
            disorders = {c: p for c, p in cond_probs.items() if c != "Normal"}
            if prob >= self.threshold and disorders:
                suspected = max(disorders, key=disorders.get)
        is_dis = prob >= self.threshold
        risk = "high" if (suspected == "Suicidal" or prob >= 0.9) and is_dis else ("medium" if is_dis else "low")
        explanation = self.explain(frame) if explain else []
        return Prediction(
            disorder_probability=round(prob, 4), is_disorder=bool(is_dis), risk_level=risk,
            suspected_condition=suspected, condition_probabilities=cond_probs, model_version=self.version,
            threshold=round(self.threshold, 4), latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            features={k: round(v, 4) for k, v in num.items()}, explanation=explanation)
