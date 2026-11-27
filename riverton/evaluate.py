"""Row metrics and pick-quality metrics on held-out content."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from riverton.config import ENGAGED_THRESHOLD, WEIGHTS


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    if total == 0:
        return float("nan")
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (y_prob >= edges[index]) & (y_prob <= edges[index + 1])
        else:
            mask = (y_prob >= edges[index]) & (y_prob < edges[index + 1])
        if mask.sum() == 0:
            continue
        error += (mask.sum() / total) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(error)


def regression_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) < 2:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_block(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = y_true.astype(int)
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    labels_ok = len(np.unique(y_true)) > 1
    predicted = (y_prob >= ENGAGED_THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if labels_ok else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if labels_ok else np.nan,
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "ece": expected_calibration_error(y_true, y_prob),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "threshold": ENGAGED_THRESHOLD,
    }


def row_metric_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    segment: np.ndarray,
    *,
    model: str,
    domain: str,
    outcome: str,
    task: str,
) -> pd.DataFrame:
    rows = []
    for name in ("A", "B", "C"):
        mask = (segment == name) & np.isfinite(y_true) & np.isfinite(y_pred)
        if mask.sum() == 0:
            continue
        block = {"model": model, "domain": domain, "outcome": outcome, "segment": name, "level": "row"}
        if task == "clf":
            block.update(classification_block(y_true[mask], y_pred[mask]))
        else:
            block.update(regression_block(y_true[mask], y_pred[mask]))
        rows.append(block)
    return pd.DataFrame(rows)


def _rank_one(group: pd.DataFrame) -> dict | None:
    group = group.dropna(subset=["y", "p"])
    if len(group) < 2:
        return None
    if group["p"].nunique() < 2 or group["y"].nunique() < 2:
        spearman = np.nan
    else:
        spearman = float(group["p"].corr(group["y"], method="spearman"))
    best = group.loc[group["y"].idxmax()]
    pick = group.loc[group["p"].idxmax()]
    return {
        "spearman": spearman,
        "top1": float(best["decision_id"] == pick["decision_id"]),
        "regret": float(best["y"] - pick["y"]),
    }


def _aggregate(records: list[dict], model: str, domain: str, outcome: str, segment: str) -> dict:
    frame = pd.DataFrame(records)
    return {
        "model": model,
        "domain": domain,
        "outcome": outcome,
        "segment": segment,
        "level": "decision",
        "spearman": float(frame["spearman"].mean(skipna=True)),
        "top1": float(frame["top1"].mean()),
        "regret": float(frame["regret"].mean()),
    }


def decision_metric_frame(table: pd.DataFrame, *, domain: str) -> pd.DataFrame:
    """table columns: model, outcome, fold, decision_id, segment, y, p, and event_id for events."""
    rows = []
    within_event = domain == "event"
    for (model, outcome, segment), subset in table.groupby(["model", "outcome", "segment"]):
        records = []
        if within_event:
            for (_, _), group in subset.groupby(["fold", "event_id"]):
                scored = _rank_one(group)
                if scored:
                    records.append(scored)
        else:
            for _, group in subset.groupby("fold"):
                scored = _rank_one(group)
                if scored:
                    records.append(scored)
        if records:
            rows.append(_aggregate(records, model, domain, outcome, segment))
    if table.empty:
        return pd.DataFrame(rows)
    target_rows = _target_metrics(table, domain)
    return pd.concat([pd.DataFrame(rows), target_rows], ignore_index=True)


def _target_metrics(table: pd.DataFrame, domain: str) -> pd.DataFrame:
    rows = []
    within_event = domain == "event"
    keys = ["model", "outcome", "fold", "decision_id"]
    if within_event:
        keys.append("event_id")
    for (model, outcome), subset in table.groupby(["model", "outcome"]):
        for target, weights in WEIGHTS.items():
            if target == "A":
                continue
            pieces = []
            for segment, weight in weights.items():
                if weight == 0:
                    continue
                part = subset.loc[subset["segment"] == segment, keys + ["y", "p"]].rename(
                    columns={"y": f"y_{segment}", "p": f"p_{segment}"}
                )
                pieces.append(part)
            merged = pieces[0]
            for part in pieces[1:]:
                merged = merged.merge(part, on=keys, how="inner")
            if merged.empty:
                continue
            merged["y"] = 0.0
            merged["p"] = 0.0
            for segment, weight in weights.items():
                if weight == 0:
                    continue
                merged["y"] += weight * merged[f"y_{segment}"]
                merged["p"] += weight * merged[f"p_{segment}"]
            records = []
            group_keys = ["fold", "event_id"] if within_event else ["fold"]
            for _, group in merged.groupby(group_keys):
                scored = _rank_one(group)
                if scored:
                    records.append(scored)
            if records:
                rows.append(_aggregate(records, model, domain, outcome, target))
    return pd.DataFrame(rows)


SINGLE_MODELS = ("ridge", "lgbm", "mlp", "segment_ridge", "segment_ridge_weighted", "hist_mean")
BLEND_MODELS = ("stack", "nn_blend")


def choose_ship(metrics: pd.DataFrame, domain: str, outcome: str) -> tuple[str, str]:
    """Lowest mean regret on segments A, B, and C. A blend must strictly beat every single model."""
    decision = metrics[
        (metrics["domain"] == domain)
        & (metrics["outcome"] == outcome)
        & (metrics["level"] == "decision")
        & (metrics["segment"].isin(["A", "B", "C"]))
    ]
    summary = (
        decision.groupby("model", as_index=False)
        .agg(regret=("regret", "mean"), spearman=("spearman", "mean"))
        .sort_values(["regret", "spearman"], ascending=[True, False])
    )
    singles = summary[summary["model"].isin(SINGLE_MODELS)]
    if singles.empty:
        raise ValueError(f"No single-model decision rows for {domain} {outcome}")
    best_single = singles.iloc[0]
    blends = summary[summary["model"].isin(BLEND_MODELS)]
    if not blends.empty and float(blends.iloc[0]["regret"]) < float(best_single["regret"]) - 1e-6:
        chosen = blends.iloc[0]
        reason = (
            f"{chosen['model']} regret {chosen['regret']:.4f} is lower than the best single model "
            f"({best_single['model']} at {best_single['regret']:.4f}) on held-out {outcome}."
        )
        return str(chosen["model"]), reason
    if blends.empty:
        reason = (
            f"{best_single['model']} has the best regret ({best_single['regret']:.4f}) "
            f"on held-out {outcome}."
        )
    else:
        reason = (
            f"{best_single['model']} has the best single-model regret ({best_single['regret']:.4f}) "
            f"on held-out {outcome}. Blends do not reduce regret, so the single model ships."
        )
    return str(best_single["model"]), reason


def bootstrap_regret(table: pd.DataFrame, domain: str, outcome: str, model: str, n_boot: int = 200, seed: int = 42) -> dict:
    """Resample held-out content groups and recompute mean regret on A, B, and C."""
    subset = table[
        (table["model"] == model)
        & (table["outcome"] == outcome)
        & (table["segment"].isin(["A", "B", "C"]))
    ].copy()
    if subset.empty:
        return {"mean": np.nan, "low": np.nan, "high": np.nan}
    rng = np.random.default_rng(seed)
    scores = []
    within_event = domain == "event" and "event_id" in subset.columns
    for _ in range(n_boot):
        segment_scores = []
        for segment in ("A", "B", "C"):
            part = subset[subset["segment"] == segment]
            regrets = []
            if within_event:
                groups = [group for _, group in part.groupby(["fold", "event_id"])]
                if not groups:
                    continue
                drawn = rng.integers(0, len(groups), size=len(groups))
                for index in drawn:
                    scored = _rank_one(groups[index])
                    if scored:
                        regrets.append(scored["regret"])
            else:
                for _, group in part.groupby("fold"):
                    ids = group["decision_id"].astype(str).unique()
                    if len(ids) < 2:
                        continue
                    drawn = rng.choice(ids, size=len(ids), replace=True)
                    copies = []
                    for draw_index, item in enumerate(drawn):
                        chunk = group.loc[group["decision_id"].astype(str) == item].copy()
                        chunk["decision_id"] = f"{item}-{draw_index}"
                        copies.append(chunk)
                    scored = _rank_one(pd.concat(copies, ignore_index=True))
                    if scored:
                        regrets.append(scored["regret"])
            if regrets:
                segment_scores.append(float(np.mean(regrets)))
        if segment_scores:
            scores.append(float(np.mean(segment_scores)))
    if not scores:
        return {"mean": np.nan, "low": np.nan, "high": np.nan}
    array = np.asarray(scores, dtype=float)
    return {
        "mean": float(array.mean()),
        "low": float(np.quantile(array, 0.025)),
        "high": float(np.quantile(array, 0.975)),
    }
