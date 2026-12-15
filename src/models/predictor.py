"""Model loading (with integrity check) and single-text inference used by API and Kafka consumer.

One 4-class model (Normal / Anxiety / Depression / Suicidal) answers everything:
  disorder probability = 1 - P(Normal), compared with the threshold chosen on val;
  suspected condition  = the most probable disorder class (only when a disorder is detected);
  P(Suicidal)          = Kafka priority routing (src.models.routing)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import re
import threading

import joblib
import numpy as np
import pandas as pd

from src.data.cleaning import clean_text, is_informative
from src.features.build import enrich_one, model_features_from_enriched
from src.features.lexicon import lexicon_info, load_lexicon
from src.models.routing import DEFAULT_PRIORITY_THRESHOLD


ARTIFACT = "classifier.joblib"
NORMAL = "Normal"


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
    def __init__(self, bundle: dict, card: dict | None = None):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.version = bundle["version"]
        self.numeric_features = bundle["numeric_features"]
        self.classes = [str(c) for c in self.pipeline.classes_]
        if NORMAL not in self.classes or "Suicidal" not in self.classes:
            raise ModelIntegrityError(f"model must predict Normal and Suicidal, got {self.classes}")
        self.normal_idx = self.classes.index(NORMAL)
        self.card = card or {}
        clf = self.pipeline.steps[-1][1]
        if hasattr(clf, "booster_"):
            clf.set_params(n_jobs=1)  # one text per call: thread start-up costs more than it saves
        # TreeSHAP of the 4-class model only needs the Normal-class trees (1/4 of them): built once here
        # LightGBM 4.5 corrupts memory when pred_contrib runs in several threads at once (FastAPI serves sync
        # endpoints from a thread pool), so explanations are computed one at a time within a process
        self._shap_lock = threading.Lock()
        self.explainer = class_booster(clf, self.normal_idx) if getattr(clf, "n_classes_", 2) > 2 else None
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
        load_lexicon.cache_clear()  # after a hot reload the file may be newer than the cached copy
        bundle = joblib.load(model_dir / ARTIFACT)
        for key in ("pipeline", "threshold", "version", "numeric_features"):
            if key not in bundle:
                raise ModelIntegrityError(f"model bundle is missing '{key}'")
        p = cls(bundle, card)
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

    def class_probabilities(self, frames: pd.DataFrame) -> pd.DataFrame:
        """Class probabilities of many rows at once plus p_disorder = 1 - P(Normal)."""
        proba = pd.DataFrame(self.pipeline.predict_proba(frames), columns=self.classes)
        proba["p_disorder"] = 1.0 - proba[NORMAL]
        return proba

    def priority(self, text: str) -> dict:
        """Routing decision for an incoming text: urgent (priority topic) if the model sees a disorder signal
        and P(Suicidal) >= priority_threshold. Raises if the model cannot score the text."""
        pred = self.predict(text, explain=False)
        p_suicidal = pred.condition_probabilities["Suicidal"]
        return {"priority": bool(pred.is_disorder and p_suicidal >= self.priority_threshold),
                "method": "model", "p_suicidal": round(float(p_suicidal), 4),
                "threshold": round(self.priority_threshold, 4), "model_version": self.version}

    def explain(self, frame: pd.DataFrame, top_k: int = 5) -> list[dict]:
        """Per-prediction explanation: the features that pushed the score most.

        LightGBM: exact TreeSHAP contributions (pred_contrib, log-odds units). For the 4-class model the
        contributions to the Normal logit are taken with the opposite sign: whatever lowers P(Normal) raises
        the disorder probability 1 - P(Normal). Linear models: coefficient x feature value."""
        if self.feature_names is None or "features" not in self.pipeline.named_steps:
            return []
        xt = self.pipeline.named_steps["features"].transform(frame)
        clf = self.pipeline.steps[-1][1]
        if self.explainer is not None:
            dense = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
            with self._shap_lock:
                contrib = -self.explainer.predict(dense, pred_contrib=True, num_threads=1)[0, :-1]
        elif hasattr(clf, "booster_"):
            with self._shap_lock:
                contrib = disorder_contributions(clf, xt, self.normal_idx)[0]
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
        cp = self.pipeline.predict_proba(frame)[0]
        prob = float(1.0 - cp[self.normal_idx])
        cond_probs = {c: round(float(p), 4) for c, p in zip(self.classes, cp)}
        is_dis = prob >= self.threshold
        suspected = NORMAL
        if is_dis:
            disorders = {c: p for c, p in cond_probs.items() if c != NORMAL}
            suspected = max(disorders, key=disorders.get)
        risk = "high" if (suspected == "Suicidal" or prob >= 0.9) and is_dis else ("medium" if is_dis else "low")
        explanation = self.explain(frame) if explain else []
        return Prediction(
            disorder_probability=round(prob, 4), is_disorder=bool(is_dis), risk_level=risk,
            suspected_condition=suspected, condition_probabilities=cond_probs, model_version=self.version,
            threshold=round(self.threshold, 4), latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            features={k: round(v, 4) for k, v in num.items()}, explanation=explanation)


def disorder_contributions(clf, xt, normal_idx: int | None = None) -> np.ndarray:
    """TreeSHAP contributions towards 'disorder' (log-odds), shape (n_rows, n_features), bias dropped.

    Binary LightGBM: contributions as they are. Multiclass: minus the contributions to the Normal class."""
    raw = clf.predict(xt, pred_contrib=True)
    n_classes = getattr(clf, "n_classes_", 2)
    if n_classes > 2:
        if isinstance(raw, list):  # sparse input: one matrix per class
            raw = raw[normal_idx]
            raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
        else:
            raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
            width = raw.shape[1] // n_classes
            raw = raw[:, normal_idx * width:(normal_idx + 1) * width]
        return -raw[:, :-1]
    raw = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
    return raw[:, :-1]


def class_booster(clf, class_idx: int):
    """A LightGBM booster made of the trees of one class of a multiclass model.

    The raw score of a class is the sum of its own trees, and TreeSHAP is additive over trees, so the SHAP values
    of this booster equal the multiclass model's SHAP values for that class exactly, at 1/n_classes of the cost.
    That keeps the explanation of the 4-class model inside the latency budget."""
    import lightgbm as lgb
    n = clf.n_classes_
    head, rest = clf.booster_.model_to_string().split("\nTree=", 1)
    trees = re.split(r"\n(?=Tree=\d+\n)", ("Tree=" + rest).split("end of trees", 1)[0].strip())
    own = [re.sub(r"^Tree=\d+", f"Tree={j}", t.strip()) for j, t in enumerate(trees[class_idx::n])]
    head = re.sub(r"num_class=\d+", "num_class=1", head)
    head = re.sub(r"num_tree_per_iteration=\d+", "num_tree_per_iteration=1", head)
    head = re.sub(r"objective=multiclass\S*( num_class:\d+)?", "objective=regression", head)
    head = re.sub(r"\ntree_sizes=[^\n]*", "", head)
    return lgb.Booster(model_str=head.rstrip() + "\n\n" + "\n\n".join(own) + "\n\nend of trees\n")
