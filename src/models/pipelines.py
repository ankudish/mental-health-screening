"""Model pipelines and hyper-parameter search spaces."""
from __future__ import annotations

from lightgbm import LGBMClassifier
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import RANDOM_STATE
from src.features.build import MODEL_NUMERIC_FEATURES

TEXT_COL = "text_clean"


def _tfidf(max_features: int = 50000, ngram=(1, 2), min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=ngram, min_df=min_df, max_df=0.9, max_features=max_features,
                           sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b[\w']+\b")


def text_only(tfidf: TfidfVectorizer | None = None) -> ColumnTransformer:
    return ColumnTransformer([("tfidf", tfidf or _tfidf(), TEXT_COL)])


def text_plus_numeric(tfidf: TfidfVectorizer | None = None, scale: bool = True) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("tfidf", tfidf or _tfidf(), TEXT_COL), ("num", num, MODEL_NUMERIC_FEATURES)])


def baseline_logreg() -> Pipeline:
    """Baseline v0: TF-IDF (word unigrams+bigrams) + Logistic Regression, default params."""
    return Pipeline([("features", text_only()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))])


def logreg() -> Pipeline:
    return Pipeline([("features", text_plus_numeric()),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear",
                                                random_state=RANDOM_STATE))])


def linear_svm() -> Pipeline:
    return Pipeline([("features", text_plus_numeric()),
                     ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000))])


def lightgbm() -> Pipeline:
    return Pipeline([("features", text_plus_numeric(_tfidf(max_features=20000), scale=False)),
                     ("clf", LGBMClassifier(objective="binary", class_weight="balanced", random_state=RANDOM_STATE,
                                            n_jobs=-1, verbose=-1))])


CLASSES = ["Normal", "Anxiety", "Depression", "Suicidal"]
# production model: hyper-parameters selected on val macro-F1 (src.experiments.condition_compare)
FINAL_PARAMS = {"n_estimators": 800, "learning_rate": 0.05, "num_leaves": 31}


def lightgbm_multiclass(n_estimators: int = 800, learning_rate: float = 0.05, num_leaves: int = 31) -> Pipeline:
    """The production model: one 4-class LightGBM (Normal / Anxiety / Depression / Suicidal).

    P(disorder) = 1 - P(Normal) is thresholded for the disorder decision; the class probabilities give the
    suspected condition and P(Suicidal) for Kafka priority routing."""
    return Pipeline([("features", text_plus_numeric(_tfidf(max_features=20000), scale=False)),
                     ("clf", LGBMClassifier(objective="multiclass", class_weight="balanced",
                                            n_estimators=n_estimators, learning_rate=learning_rate,
                                            num_leaves=num_leaves, colsample_bytree=0.5,
                                            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1))])


def mlp() -> Pipeline:
    return Pipeline([("features", text_only(_tfidf(max_features=50000))),
                     ("svd", TruncatedSVD(n_components=300, random_state=RANDOM_STATE)),
                     ("scale", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=200,
                                           random_state=RANDOM_STATE))])


SEARCH_SPACES = {
    "logreg": {
        "features__tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "features__tfidf__min_df": [1, 2, 3],
        "features__tfidf__max_features": [30000, 50000, 100000],
        "clf__C": loguniform(0.3, 30),
        "clf__penalty": ["l2", "l1"],
    },
    "linear_svm": {
        "features__tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "features__tfidf__min_df": [1, 2, 3],
        "features__tfidf__max_features": [30000, 50000, 100000],
        "clf__C": loguniform(0.02, 2),
    },
    "lightgbm": {
        "clf__n_estimators": [200, 400],
        "clf__learning_rate": [0.05, 0.1],
        "clf__num_leaves": [31, 63],
        "clf__min_child_samples": [20, 40],
        "clf__colsample_bytree": [0.3, 0.5],
        "clf__reg_lambda": [0.0, 1.0],
    },
    "mlp": {
        "svd__n_components": [200, 300, 400],
        "clf__hidden_layer_sizes": [(128,), (256,), (256, 64)],
        "clf__alpha": loguniform(1e-5, 1e-2),
        "clf__learning_rate_init": [1e-3, 3e-4],
    },
}

MODEL_FACTORIES = {"logreg": logreg, "linear_svm": linear_svm, "lightgbm": lightgbm, "mlp": mlp}
N_ITER = {"logreg": 12, "linear_svm": 10, "lightgbm": 5, "mlp": 6}
