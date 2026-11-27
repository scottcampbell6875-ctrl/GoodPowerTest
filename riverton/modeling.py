"""Estimators, content-grouped splits, and population-average predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from riverton.config import N_SPLITS, SEED
from riverton.features import EVENT_CAT, EVENT_NUM, MESSAGE_CAT, MESSAGE_NUM, finalize_event, finalize_message
from riverton.language import normalize_quote, split_sentences


def content_folds(groups: np.ndarray, n_splits: int = N_SPLITS) -> list[tuple[np.ndarray, np.ndarray]]:
    placeholder = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(placeholder, groups=groups))


def _as_text(values) -> list[str]:
    if isinstance(values, pd.DataFrame):
        series = values.iloc[:, 0]
    elif isinstance(values, pd.Series):
        series = values
    else:
        array = np.asarray(values, dtype=object)
        series = pd.Series(array[:, 0] if array.ndim == 2 else array)
    return series.fillna("").astype(str).tolist()


class SparseTfidf(BaseEstimator, TransformerMixin):
    """Fold-safe bag of words. The matrix stays sparse so ridge can use a wide vocabulary."""

    def __init__(self, max_features: int = 400, min_df: int = 2):
        self.max_features = max_features
        self.min_df = min_df

    def fit(self, X, y=None):
        self.vectorizer_ = _fit_tfidf(_as_text(X), self.max_features, self.min_df)
        return self

    def transform(self, X):
        return self.vectorizer_.transform(_as_text(X))


class TfidfSvd(BaseEstimator, TransformerMixin):
    """Compact text features for the tree and the neural net."""

    def __init__(self, max_features: int = 400, n_components: int = 32, min_df: int = 2):
        self.max_features = max_features
        self.n_components = n_components
        self.min_df = min_df

    def fit(self, X, y=None):
        self.vectorizer_ = _fit_tfidf(_as_text(X), self.max_features, self.min_df)
        matrix = self.vectorizer_.transform(_as_text(X))
        components = int(self.n_components)
        limit = min(matrix.shape[0], matrix.shape[1]) - 1
        components = max(2, min(components, limit)) if limit >= 2 else 2
        self.svd_ = TruncatedSVD(n_components=components, random_state=SEED)
        self.svd_.fit(matrix)
        return self

    def transform(self, X):
        return self.svd_.transform(self.vectorizer_.transform(_as_text(X)))


class SentenceIndicator(BaseEstimator, TransformerMixin):
    """Multi-hot of sentences seen in the training fold. A new sentence is all zeros."""

    def __init__(self, max_sentences: int = 200):
        self.max_sentences = max_sentences

    def fit(self, X, y=None):
        counts: dict[str, int] = {}
        for text in _as_text(X):
            for sentence in set(split_sentences(text)):
                counts[sentence] = counts.get(sentence, 0) + 1
        ranked = sorted(counts, key=lambda sentence: (-counts[sentence], sentence))
        self.vocabulary_ = ranked[: self.max_sentences]
        self.index_ = {sentence: index for index, sentence in enumerate(self.vocabulary_)}
        return self

    def transform(self, X):
        rows = np.zeros((len(_as_text(X)), max(len(self.vocabulary_), 1)), dtype=float)
        if not self.vocabulary_:
            return rows
        for row, text in enumerate(_as_text(X)):
            for sentence in set(split_sentences(text)):
                index = self.index_.get(sentence)
                if index is not None:
                    rows[row, index] = 1.0
        return rows


class QuoteIndicator(BaseEstimator, TransformerMixin):
    """Multi-hot of quoted response patterns seen in the training fold."""

    def fit(self, X, y=None):
        counts: dict[str, int] = {}
        for text in _as_text(X):
            if '"' not in text:
                continue
            quote = normalize_quote(text)
            if not quote:
                continue
            counts[quote] = counts.get(quote, 0) + 1
        self.vocabulary_ = sorted(quote for quote, count in counts.items() if count >= 1 and quote)
        self.index_ = {quote: index for index, quote in enumerate(self.vocabulary_)}
        return self

    def transform(self, X):
        rows = np.zeros((len(_as_text(X)), max(len(self.vocabulary_), 1)), dtype=float)
        if not self.vocabulary_:
            return rows
        for row, text in enumerate(_as_text(X)):
            if '"' not in text:
                continue
            index = self.index_.get(normalize_quote(text))
            if index is not None:
                rows[row, index] = 1.0
        return rows


def _fit_tfidf(texts: list[str], max_features: int, min_df: int) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        stop_words="english",
    )
    try:
        vectorizer.fit(texts)
    except ValueError:
        vectorizer.set_params(min_df=1)
        vectorizer.fit(texts)
    if len(getattr(vectorizer, "vocabulary_", {})) < 8 and min_df > 1:
        vectorizer.set_params(min_df=1)
        vectorizer.fit(texts)
    return vectorizer


def make_preprocessor(domain: str, family: str = "ridge", max_features: int = 400, svd_components: int = 32) -> ColumnTransformer:
    numeric = MESSAGE_NUM if domain == "message" else EVENT_NUM
    categorical = MESSAGE_CAT if domain == "message" else EVENT_CAT
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
            (
                "txt",
                SparseTfidf(max_features=max_features) if family == "ridge" else TfidfSvd(max_features=max_features, n_components=svd_components),
                "text",
            ),
            ("sent", SentenceIndicator(), "text"),
            ("quote", QuoteIndicator(), "text"),
        ],
        remainder="drop",
        sparse_threshold=0.3 if family == "ridge" else 0.0,
    )


def make_model(family: str, task: str, ridge_alpha: float = 1.0):
    """The estimator only. Text fitting stays in the preprocessor so several outcomes can share it."""
    if family == "ridge":
        return Ridge(alpha=ridge_alpha) if task == "reg" else LogisticRegression(max_iter=250, C=1.0)
    if family == "lgbm":
        shared = dict(
            n_estimators=80,
            learning_rate=0.08,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.8,
            random_state=SEED,
            verbosity=-1,
            n_jobs=1,
        )
        return LGBMRegressor(**shared) if task == "reg" else LGBMClassifier(**shared)
    if family == "mlp":
        shared = dict(
            hidden_layer_sizes=(32,),
            alpha=1e-3,
            max_iter=20,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=4,
            random_state=SEED,
            learning_rate_init=1e-3,
        )
        return MLPRegressor(**shared) if task == "reg" else MLPClassifier(**shared)
    raise KeyError(family)


def make_estimator(
    domain: str,
    family: str,
    task: str,
    max_features: int = 400,
    ridge_alpha: float = 1.0,
    svd_components: int = 32,
) -> Pipeline:
    model = make_model(family, task, ridge_alpha)
    return Pipeline(
        [("pre", make_preprocessor(domain, family, max_features, svd_components)), ("model", model)]
    )


def prepare_frame(frame: pd.DataFrame, domain: str) -> pd.DataFrame:
    return finalize_message(frame) if domain == "message" else finalize_event(frame)


def predict_values(model, frame: pd.DataFrame, task: str) -> np.ndarray:
    if task == "clf":
        probabilities = model.predict_proba(frame)
        classes = list(model.named_steps["model"].classes_)
        if 1 not in classes:
            return np.zeros(len(frame))
        return probabilities[:, classes.index(1)]
    return np.asarray(model.predict(frame), dtype=float)


def population_means(model, people: pd.DataFrame, contents: pd.DataFrame, domain: str, task: str, id_col: str) -> pd.DataFrame:
    overlap = (set(people.columns) & set(contents.columns)) - set()
    if overlap:
        raise ValueError(f"Person and content columns overlap: {sorted(overlap)}")
    pieces = []
    batch = 20
    for start in range(0, len(contents), batch):
        chunk = contents.iloc[start : start + batch].copy()
        chunk["_k"] = 1
        people_keyed = people.copy()
        people_keyed["_k"] = 1
        crossed = people_keyed.merge(chunk, on="_k").drop(columns="_k")
        prepared = prepare_frame(crossed, domain)
        predicted = predict_values(model, prepared, task)
        held = prepared[[id_col, "segment"]].copy()
        held["pred"] = predicted
        if "event_id" in prepared.columns and id_col != "event_id":
            held["event_id"] = prepared["event_id"].to_numpy()
        pieces.append(held)
    combined = pd.concat(pieces, ignore_index=True)
    keys = [id_col, "segment"] + (["event_id"] if "event_id" in combined.columns else [])
    return combined.groupby(keys, as_index=False)["pred"].mean()


def fit_meta(task: str):
    if task == "clf":
        return LogisticRegression(max_iter=250)
    return Ridge(alpha=1.0)


def nonnegative_weights(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Blend weights that stay non-negative and sum to one. Fit on out-of-fold base predictions."""
    width = matrix.shape[1]
    usable = np.isfinite(target) & np.isfinite(matrix).all(axis=1)
    if int(usable.sum()) < width:
        return np.ones(width) / width
    model = LinearRegression(positive=True, fit_intercept=False)
    model.fit(matrix[usable], target[usable])
    weights = np.clip(np.asarray(model.coef_, dtype=float).ravel(), 0, None)
    total = float(weights.sum())
    if total <= 0:
        return np.ones(width) / width
    return weights / total


def meta_predict(meta, matrix: np.ndarray, task: str) -> np.ndarray:
    if task == "clf":
        probabilities = meta.predict_proba(matrix)
        classes = list(meta.classes_)
        if 1 not in classes:
            return np.zeros(len(matrix))
        return probabilities[:, classes.index(1)]
    return np.asarray(meta.predict(matrix), dtype=float)


def fresh(estimator):
    return clone(estimator)
