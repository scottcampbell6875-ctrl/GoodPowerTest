"""Segment-level benchmarks, the text ablation, and the template holdout.

These sit on the same outer content folds as the resident models. They predict
the content-segment mean directly. Ablation and template-holdout rows are
reported beside the official decision metrics and are not eligible to ship.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from riverton.config import SEED
from riverton.features import _flags
from riverton.language import normalize_quote, split_sentences
from riverton.modeling import SparseTfidf, content_folds

FLAG_COLUMNS = [
    "has_number",
    "flag_cost",
    "flag_climate",
    "flag_fairness",
    "flag_local",
    "flag_urgency",
    "flag_peer",
    "flag_evidence",
    "flag_accountability",
]


def content_table(frame: pd.DataFrame, domain: str, outcome: str) -> pd.DataFrame:
    id_col = "message_id" if domain == "message" else "option_id"
    group_col = "message_id" if domain == "message" else "event_id"
    usable = frame.loc[np.isfinite(frame[outcome].to_numpy(dtype=float))].copy()
    columns = [id_col, "segment", group_col, "text", "messenger"]
    if domain == "message":
        columns += ["cta", "word_count"]
    else:
        columns += ["strategy", "tone", "response_hours", "event_type", "severity", "description", "response_text"]
    columns = list(dict.fromkeys(columns))
    means = usable.groupby([id_col, "segment"], as_index=False)[outcome].mean().rename(columns={outcome: "y"})
    counts = usable.groupby([id_col, "segment"], as_index=False).size().rename(columns={"size": "n"})
    attributes = usable.groupby([id_col, "segment"], as_index=False).agg(
        **{column: (column, "first") for column in columns if column not in {id_col, "segment"}}
    )
    table = means.merge(counts, on=[id_col, "segment"]).merge(attributes, on=[id_col, "segment"])
    table["decision_id"] = table[id_col]
    table["group_id"] = table[group_col]
    return _with_flags(table, domain)


def _with_flags(table: pd.DataFrame, domain: str) -> pd.DataFrame:
    frame = table.copy()
    flags = _flags(frame["text"].fillna(""))
    for column in flags.columns:
        frame[column] = flags[column].to_numpy()
    frame["word_count"] = frame["text"].fillna("").astype(str).str.split().str.len().astype(float)
    if domain == "event":
        hours = pd.to_numeric(frame.get("response_hours"), errors="coerce")
        frame["hours_missing"] = hours.isna().astype(float)
        frame["log1p_hours"] = np.where(frame["hours_missing"] > 0, 0.0, np.log1p(hours.fillna(0)))
        frame["severity"] = pd.to_numeric(frame["severity"], errors="coerce")
    return frame


def _columns(domain: str, mode: str) -> tuple[list[str], list[str], bool]:
    numeric = ["word_count", *FLAG_COLUMNS] if mode != "metadata" else ["word_count"]
    if domain == "message":
        categorical = ["segment", "messenger", "cta"]
    else:
        categorical = ["segment", "messenger", "strategy", "tone", "event_type"]
        numeric = (["severity", "log1p_hours", "hours_missing"] + numeric) if mode != "metadata" else [
            "severity",
            "log1p_hours",
            "hours_missing",
            "word_count",
        ]
        if mode == "metadata":
            numeric = ["severity", "log1p_hours", "hours_missing", "word_count"]
    use_text = mode == "text"
    return numeric, categorical, use_text


def make_segment_pipeline(domain: str, mode: str, max_features: int, alpha: float) -> Pipeline:
    numeric, categorical, use_text = _columns(domain, mode)
    transformers = [
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            ),
            numeric,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                ]
            ),
            categorical,
        ),
    ]
    if use_text:
        transformers.append(("txt", SparseTfidf(max_features=max_features), "text"))
    return Pipeline(
        [
            ("pre", ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _predict_fold(model, test: pd.DataFrame, id_col: str, group_col: str, fold: int, model_name: str) -> pd.DataFrame:
    predicted = np.asarray(model.predict(test), dtype=float)
    held = test[[id_col, "segment", "y"]].copy()
    held["p"] = predicted
    held["fold"] = fold
    held["model"] = model_name
    held["decision_id"] = held[id_col]
    if group_col != id_col and group_col in test.columns:
        held["event_id"] = test[group_col].to_numpy()
    elif "event_id" in test.columns and id_col != "event_id":
        held["event_id"] = test["event_id"].to_numpy()
    return held


def oof_by_group(
    table: pd.DataFrame,
    group_folds: list[tuple[set[str], set[str]]],
    *,
    domain: str,
    id_col: str,
    group_col: str,
    params_by_fold: list[dict],
    mode: str,
    model_name: str,
    weighted: bool = False,
) -> pd.DataFrame:
    pieces = []
    labels = table[group_col].astype(str)
    for fold, (train_groups, test_groups) in enumerate(group_folds):
        train = table.loc[labels.isin(train_groups)]
        test = table.loc[labels.isin(test_groups)]
        if train.empty or test.empty:
            continue
        params = params_by_fold[fold]
        model = make_segment_pipeline(domain, mode, params["max_features"], params["ridge_alpha"])
        target = train["y"].to_numpy(dtype=float)
        if weighted:
            model.fit(train, target, model__sample_weight=train["n"].to_numpy(dtype=float))
        else:
            model.fit(train, target)
        pieces.append(_predict_fold(model, test, id_col, group_col, fold, model_name))
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def fit_segment_pipeline(table: pd.DataFrame, domain: str, params: dict, mode: str = "text", weighted: bool = False):
    model = make_segment_pipeline(domain, mode, params["max_features"], params["ridge_alpha"])
    target = table["y"].to_numpy(dtype=float)
    if weighted:
        model.fit(table, target, model__sample_weight=table["n"].to_numpy(dtype=float))
    else:
        model.fit(table, target)
    return model


def hist_oof(table: pd.DataFrame, group_folds: list[tuple[set[str], set[str]]], id_col: str, group_col: str) -> pd.DataFrame:
    pieces = []
    labels = table[group_col].astype(str)
    for fold, (train_groups, test_groups) in enumerate(group_folds):
        train = table.loc[labels.isin(train_groups)]
        test = table.loc[labels.isin(test_groups)]
        if train.empty or test.empty:
            continue
        means = {
            segment: float(np.average(part["y"], weights=part["n"]))
            for segment, part in train.groupby("segment")
        }
        held = test[[id_col, "segment", "y"]].copy()
        held["p"] = held["segment"].map(means).astype(float)
        held["fold"] = fold
        held["model"] = "hist_mean"
        held["decision_id"] = held[id_col]
        if "event_id" in test.columns and id_col != "event_id":
            held["event_id"] = test["event_id"].to_numpy()
        pieces.append(held)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def group_folds_from_frame(frame: pd.DataFrame, group_col: str, n_splits: int = 5) -> list[tuple[set[str], set[str]]]:
    groups = frame[group_col].astype(str).to_numpy()
    folds = []
    for train_index, test_index in content_folds(groups, n_splits=n_splits):
        train_groups = set(frame.iloc[train_index][group_col].astype(str))
        test_groups = set(frame.iloc[test_index][group_col].astype(str))
        folds.append((train_groups, test_groups))
    return folds


def message_template_groups(frame: pd.DataFrame) -> pd.Series:
    """Group near-duplicate messages by the rarest sentence they use."""
    parsed = [split_sentences(text) for text in frame.drop_duplicates("message_id")["text"].fillna("")]
    ids = frame.drop_duplicates("message_id")["message_id"].tolist()
    counts: dict[str, int] = {}
    for sentences in parsed:
        for sentence in set(sentences):
            counts[sentence] = counts.get(sentence, 0) + 1
    family = {}
    for message_id, sentences in zip(ids, parsed):
        if not sentences:
            family[message_id] = "empty"
            continue
        family[message_id] = min(sentences, key=lambda sentence: (counts[sentence], sentence))
    return frame["message_id"].map(family)


def event_template_groups(frame: pd.DataFrame) -> pd.Series:
    return frame["response_text"].fillna("").map(normalize_quote) if "response_text" in frame.columns else frame["text"].map(normalize_quote)


def template_holdout(table: pd.DataFrame, domain: str, params: dict, id_col: str) -> pd.DataFrame:
    """Hold out a whole quote pattern or a near-duplicate message family. Separate from the official score."""
    if domain == "message":
        families = message_template_groups(table)
        group_name = "template"
    else:
        source = table["response_text"] if "response_text" in table.columns else table["text"]
        families = source.fillna("").map(normalize_quote)
        group_name = "template"
    work = table.copy()
    work[group_name] = families.to_numpy()
    n_groups = int(work[group_name].nunique())
    if n_groups < 3:
        return pd.DataFrame()
    splits = min(5, n_groups)
    folds = group_folds_from_frame(work, group_name, n_splits=splits)
    params_by_fold = [params for _ in folds]
    scored = oof_by_group(
        work,
        folds,
        domain=domain,
        id_col=id_col,
        group_col=group_name,
        params_by_fold=params_by_fold,
        mode="text",
        model_name="template_holdout",
        weighted=False,
    )
    scored["template_groups"] = n_groups
    return scored
