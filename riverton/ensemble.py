"""Nested ensemble weights.

Outer test content never enters a base-model fit that is used to train the
stacking coefficients. Those coefficients are fit on an inner grouped
cross-validation of the outer training groups, then applied to base predictions
that were themselves produced without the outer test groups.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from riverton.modeling import content_folds, make_model, make_preprocessor

FAMILIES = ("ridge", "lgbm", "mlp")
FAMILY_INDEX = {name: index for index, name in enumerate(FAMILIES)}
INNER_SPLITS = 3


def iter_inner_indices(row_index: np.ndarray, groups: np.ndarray, n_splits: int = INNER_SPLITS):
    """Yield absolute train and test positions. Both are subsets of row_index."""
    row_index = np.asarray(row_index)
    groups = np.asarray(groups).astype(str)
    unique = len(set(groups.tolist()))
    splits = min(n_splits, unique)
    if splits < 2:
        raise ValueError("Inner ensemble training needs at least two content groups")
    for local_train, local_test in content_folds(groups, n_splits=splits):
        yield row_index[local_train], row_index[local_test]


def _predict_bare(estimator, matrix, task: str) -> np.ndarray:
    if task == "clf":
        probabilities = estimator.predict_proba(matrix)
        classes = list(estimator.classes_)
        if 1 not in classes:
            return np.zeros(matrix.shape[0])
        return np.asarray(probabilities[:, classes.index(1)], dtype=float)
    return np.asarray(estimator.predict(matrix), dtype=float)


def _take_rows(matrix, positions: np.ndarray):
    return matrix[np.asarray(positions)]


def inner_oof_matrix(
    frame,
    row_index: np.ndarray,
    group_col: str,
    domain: str,
    params: dict,
    outcomes: tuple[tuple[str, str], ...],
    n_splits: int = INNER_SPLITS,
) -> dict[str, np.ndarray]:
    """Base predictions for row_index. Rows outside row_index stay missing."""
    row_index = np.asarray(row_index)
    groups = frame.iloc[row_index][group_col].astype(str).to_numpy()
    result = {outcome: np.full((len(frame), len(FAMILIES)), np.nan) for outcome, _task in outcomes}
    y_cache = {outcome: frame[outcome].to_numpy(dtype=float) for outcome, _task in outcomes}
    for fold_number, (abs_train, abs_test) in enumerate(iter_inner_indices(row_index, groups, n_splits), start=1):
        print(f"    inner {domain} fold {fold_number}", flush=True)
        usable = np.zeros(len(abs_train), dtype=bool)
        for outcome, _task in outcomes:
            usable |= np.isfinite(y_cache[outcome][abs_train])
        if int(usable.sum()) < 20:
            continue
        fit_rows = abs_train[usable]
        train_x = frame.iloc[fit_rows]
        pre_ridge = make_preprocessor(domain, "ridge", params["max_features"], params["svd_components"])
        pre_tree = make_preprocessor(domain, "lgbm", params["max_features"], params["svd_components"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            pre_ridge.fit(train_x)
            pre_tree.fit(train_x)
        ridge_train = pre_ridge.transform(train_x)
        ridge_test = pre_ridge.transform(frame.iloc[abs_test])
        tree_train = pre_tree.transform(train_x)
        tree_test = pre_tree.transform(frame.iloc[abs_test])
        # fit_rows is abs_train[usable], so outcome masks are relative to fit_rows.
        for outcome, task in outcomes:
            y = y_cache[outcome]
            train_ok = np.isfinite(y[fit_rows])
            test_ok = np.isfinite(y[abs_test])
            if int(train_ok.sum()) < 20 or int(test_ok.sum()) == 0:
                continue
            y_fit = y[fit_rows][train_ok]
            y_model = y_fit if task == "reg" else y_fit.astype(int)
            train_positions = np.flatnonzero(train_ok)
            test_positions = np.flatnonzero(test_ok)
            specs = (
                ("ridge", ridge_train, ridge_test, params["ridge_alpha"]),
                ("lgbm", tree_train, tree_test, params["ridge_alpha"]),
                ("mlp", tree_train, tree_test, params["ridge_alpha"]),
            )
            destination = abs_test[test_ok]
            for family, trained, held, alpha in specs:
                try:
                    estimator = make_model(family, task, alpha)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        estimator.fit(_take_rows(trained, train_positions), y_model)
                        predicted = _predict_bare(estimator, _take_rows(held, test_positions), task)
                except ValueError:
                    continue
                result[outcome][destination, FAMILY_INDEX[family]] = predicted
    return result
