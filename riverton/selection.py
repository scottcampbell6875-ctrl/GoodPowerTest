"""Inner grouped search for text width, ridge penalty, and SVD size.

The search scores content-segment means, not resident rows. LightGBM and the
neural net keep their fixed hyperparameters. The chosen sizes are then used
by the resident-level models on the same outer fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from riverton.config import SEED
from riverton.modeling import content_folds

WIDTHS = (400, 1200)
ALPHAS = (0.3, 1.0, 3.0)
SVD_SIZES = (32, 64)


def _vectorizer(texts: list[str], width: int) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(max_features=width, ngram_range=(1, 2), min_df=2, stop_words="english")
    try:
        vectorizer.fit(texts)
    except ValueError:
        vectorizer.set_params(min_df=1)
        vectorizer.fit(texts)
    if len(vectorizer.vocabulary_) < 8:
        vectorizer.set_params(min_df=1)
        vectorizer.fit(texts)
    return vectorizer


def _regret(frame: pd.DataFrame, rank_col: str) -> float:
    regrets = []
    for _, subset in frame.groupby("segment"):
        for _, group in subset.groupby(rank_col):
            if len(group) < 2 or group["p"].nunique() < 1:
                continue
            best = float(group.loc[group["y"].idxmax(), "y"])
            pick = float(group.loc[group["p"].idxmax(), "y"])
            regrets.append(best - pick)
    if not regrets:
        return 1.0
    return float(np.mean(regrets))


def _proxy_regret(
    table: pd.DataFrame,
    folds,
    group_col: str,
    width: int,
    alpha: float,
    svd: int | None,
    rank_col: str,
) -> float:
    pieces = []
    for fold, (train_index, test_index) in enumerate(folds):
        train = table.iloc[train_index]
        test = table.iloc[test_index]
        if train[group_col].nunique() < 2 or test.empty:
            continue
        vectorizer = _vectorizer(train["text"].fillna("").astype(str).tolist(), width)
        x_train = vectorizer.transform(train["text"].fillna("").astype(str))
        x_test = vectorizer.transform(test["text"].fillna("").astype(str))
        if svd is not None and min(x_train.shape) > 3:
            components = min(svd, x_train.shape[0] - 1, x_train.shape[1] - 1)
            if components >= 2:
                reducer = TruncatedSVD(n_components=components, random_state=SEED)
                x_train = reducer.fit_transform(x_train)
                x_test = reducer.transform(x_test)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        seg_train = encoder.fit_transform(train[["segment"]])
        seg_test = encoder.transform(test[["segment"]])
        if sparse.issparse(x_train):
            x_train = sparse.hstack([x_train, sparse.csr_matrix(seg_train)]).tocsr()
            x_test = sparse.hstack([x_test, sparse.csr_matrix(seg_test)]).tocsr()
        else:
            x_train = np.hstack([np.asarray(x_train), seg_train])
            x_test = np.hstack([np.asarray(x_test), seg_test])
        model = Ridge(alpha=alpha)
        model.fit(x_train, train["y"].to_numpy(dtype=float))
        predicted = np.asarray(model.predict(x_test), dtype=float)
        held = test[[group_col, "segment", "y"]].copy()
        held["p"] = predicted
        held["fold"] = fold
        pieces.append(held)
    if not pieces:
        return 1.0
    return _regret(pd.concat(pieces, ignore_index=True), rank_col)


def select_text_params(table: pd.DataFrame, group_col: str, id_col: str | None = None) -> dict:
    """Choose text width and penalty on inner grouped folds of this training slice."""
    groups = table[group_col].astype(str).to_numpy()
    n_groups = int(table[group_col].nunique())
    if n_groups < 4 or len(table) < 12:
        return {"max_features": 400, "ridge_alpha": 1.0, "svd_components": 32}
    folds = content_folds(groups, n_splits=3 if n_groups >= 3 else 2)
    decision_id = id_col or group_col
    rank_col = "fold" if decision_id == group_col else group_col
    best_regret = None
    best_width = 400
    best_alpha = 1.0
    for width in WIDTHS:
        for alpha in ALPHAS:
            regret = _proxy_regret(table, folds, group_col, width, alpha, None, rank_col)
            if best_regret is None or regret < best_regret:
                best_regret = regret
                best_width = width
                best_alpha = alpha
    best_svd_regret = None
    best_svd = 32
    for svd in SVD_SIZES:
        regret = _proxy_regret(table, folds, group_col, best_width, best_alpha, svd, rank_col)
        if best_svd_regret is None or regret < best_svd_regret:
            best_svd_regret = regret
            best_svd = svd
    return {"max_features": best_width, "ridge_alpha": best_alpha, "svd_components": best_svd}
