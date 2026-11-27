"""Exposure propensity as a sensitivity, not as the shipped score.

Messenger and call-to-action assignment were targeted. Cross-fit probabilities
are clipped and used only to ask whether a reweighted segment-level model would
change the practice ranking. Unmeasured confounding remains, so the comparison
is not a causal effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from riverton.config import SEED, TARGETS, WEIGHTS
from riverton.features import PERSON_CAT, PERSON_NUM
from riverton.modeling import content_folds

BALANCE_COLUMNS = ("institutional_trust", "peer_influence", "cost_sensitivity")


def _propensity_pipeline() -> Pipeline:
    numeric = [column for column in PERSON_NUM]
    categorical = [column for column in PERSON_CAT]
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    model = LogisticRegression(max_iter=400, random_state=SEED)
    return Pipeline([("pre", pre), ("model", model)])


def _clip_weights(weights: np.ndarray) -> tuple[np.ndarray, float, float]:
    low = float(np.quantile(weights, 0.05))
    high = float(np.quantile(weights, 0.95))
    high = min(high, 10.0)
    low = max(low, 0.2)
    return np.clip(weights, low, high), low, high


def _ess(weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return float((total ** 2) / np.square(weights).sum())


def _balance(frame: pd.DataFrame, treatment: str, weights: np.ndarray) -> dict:
    work = frame.copy()
    work["_w"] = weights
    report = {}
    for column in BALANCE_COLUMNS:
        values = pd.to_numeric(work[column], errors="coerce")
        raw = work.assign(_v=values).groupby(treatment)["_v"].mean()
        weighted_rows = []
        for name, part in work.groupby(treatment):
            mask = part.index
            w = work.loc[mask, "_w"].to_numpy()
            v = values.loc[mask].to_numpy(dtype=float)
            ok = np.isfinite(v) & np.isfinite(w)
            if ok.sum() == 0 or w[ok].sum() <= 0:
                weighted_rows.append((name, np.nan))
            else:
                weighted_rows.append((name, float(np.average(v[ok], weights=w[ok]))))
        weighted = pd.Series({name: value for name, value in weighted_rows})
        report[column] = {
            "raw_range": float(raw.max() - raw.min()) if len(raw) else np.nan,
            "weighted_range": float(weighted.max() - weighted.min()) if len(weighted) else np.nan,
        }
    return report


def crossfit_weights(frame: pd.DataFrame, treatment: str, group_col: str) -> np.ndarray:
    groups = frame[group_col].astype(str).to_numpy()
    features = frame[list(PERSON_NUM) + list(PERSON_CAT)]
    labels = frame[treatment].astype(str).to_numpy()
    probabilities = np.full(len(frame), np.nan)
    for train_index, test_index in content_folds(groups):
        model = _propensity_pipeline()
        model.fit(features.iloc[train_index], labels[train_index])
        proba = model.predict_proba(features.iloc[test_index])
        classes = list(model.named_steps["model"].classes_)
        class_index = {name: index for index, name in enumerate(classes)}
        for local, label in enumerate(labels[test_index]):
            index = class_index.get(label)
            probabilities[test_index[local]] = float(proba[local, index]) if index is not None else np.nan
    filled = np.where(np.isfinite(probabilities) & (probabilities > 0), probabilities, np.nan)
    median = float(np.nanmedian(filled)) if np.isfinite(filled).any() else 0.2
    filled = np.where(np.isfinite(filled), filled, median)
    return 1.0 / np.clip(filled, 1e-3, None)


def exposure_frame(exposures: pd.DataFrame, respondents: pd.DataFrame, messages: pd.DataFrame) -> pd.DataFrame:
    labeled = respondents.loc[respondents["segment"].isin(["A", "B", "C"])]
    columns = ["respondent_id", *PERSON_NUM, *PERSON_CAT]
    frame = exposures.merge(labeled[columns], on="respondent_id", how="inner")
    frame = frame.merge(messages[["message_id", "messenger", "cta", "text"]], on="message_id", how="inner")
    return frame


def propensity_summary(frame: pd.DataFrame) -> dict:
    messenger_raw = crossfit_weights(frame, "messenger", "message_id")
    cta_raw = crossfit_weights(frame, "cta", "message_id")
    messenger_w, m_low, m_high = _clip_weights(messenger_raw)
    cta_w, c_low, c_high = _clip_weights(cta_raw)
    return {
        "messenger_weights": messenger_w,
        "cta_weights": cta_w,
        "messenger_ess": _ess(messenger_w),
        "cta_ess": _ess(cta_w),
        "messenger_clip": (m_low, m_high),
        "cta_clip": (c_low, c_high),
        "n": int(len(frame)),
        "messenger_balance": _balance(frame, "messenger", messenger_w),
        "cta_balance": _balance(frame, "cta", cta_w),
    }


def weighted_content_table(frame: pd.DataFrame, weights: np.ndarray, outcome: str = "support_change") -> pd.DataFrame:
    work = frame.copy()
    work["_w"] = weights
    work = work.loc[np.isfinite(pd.to_numeric(work[outcome], errors="coerce"))]
    rows = []
    for (message_id, segment), part in work.groupby(["message_id", "segment"]):
        w = part["_w"].to_numpy(dtype=float)
        y = part[outcome].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
        if ok.sum() == 0:
            continue
        rows.append(
            {
                "message_id": message_id,
                "segment": segment,
                "y": float(np.average(y[ok], weights=w[ok])),
                "n": float(w[ok].sum()),
                "text": part["text"].iloc[0],
                "messenger": part["messenger"].iloc[0],
                "cta": part["cta"].iloc[0],
                "word_count": len(str(part["text"].iloc[0]).split()),
            }
        )
    table = pd.DataFrame(rows)
    table["decision_id"] = table["message_id"]
    table["group_id"] = table["message_id"]
    return table


def practice_picks(model, messages: pd.DataFrame) -> dict[str, str]:
    from riverton.compare import _with_flags

    rows = []
    for segment in ("A", "B", "C"):
        chunk = messages.copy()
        chunk["segment"] = segment
        rows.append(chunk)
    frame = _with_flags(pd.concat(rows, ignore_index=True), "message")
    frame["y"] = 0.0
    predicted = np.asarray(model.predict(frame), dtype=float)
    frame["pred"] = predicted
    wide = frame.pivot(index="message_id", columns="segment", values="pred")
    picks = {}
    for target, weights in WEIGHTS.items():
        score = sum(weights[segment] * wide[segment] for segment in ("A", "B", "C"))
        picks[target] = str(score.idxmax())
    return picks


def write_propensity_report(path, summary: dict, roster_picks: dict[str, str], ipw_picks: dict[str, str], plain_picks: dict[str, str]) -> None:
    changed = [target for target in TARGETS if ipw_picks.get(target) != roster_picks.get(target)]
    plain_changed = [target for target in TARGETS if plain_picks.get(target) != ipw_picks.get(target)]
    balance_lines = []
    for column, values in summary["messenger_balance"].items():
        balance_lines.append(
            f"- {column}: messenger mean range {values['raw_range']:.3f} before weights, "
            f"{values['weighted_range']:.3f} after."
        )
    lines = [
        "# Propensity sensitivity",
        "",
        "This is not the shipped score and it is not a causal effect. The roster mean remains the decision score. Weights are cross-fit inside message groups, then clipped.",
        "",
        f"Messenger inverse weights: effective sample size {summary['messenger_ess']:.0f} of {summary['n']} exposures, clip {summary['messenger_clip'][0]:.2f} to {summary['messenger_clip'][1]:.2f}.",
        f"Call-to-action inverse weights: effective sample size {summary['cta_ess']:.0f} of {summary['n']} exposures, clip {summary['cta_clip'][0]:.2f} to {summary['cta_clip'][1]:.2f}.",
        "",
        "Balance on the messenger weights:",
        *balance_lines,
        "",
        "Practice picks from the shipped roster model: "
        + ", ".join(f"{target} {roster_picks.get(target)}" for target in TARGETS)
        + ".",
        "Practice picks from the unweighted segment-level text model: "
        + ", ".join(f"{target} {plain_picks.get(target)}" for target in TARGETS)
        + ".",
        "Practice picks from the messenger-reweighted segment-level text model: "
        + ", ".join(f"{target} {ipw_picks.get(target)}" for target in TARGETS)
        + ".",
        "",
    ]
    if changed:
        lines.append(
            "The reweighted segment model changes the practice pick for "
            + ", ".join(changed)
            + " relative to the shipped roster ranking. The submission keeps the roster pick."
        )
    else:
        lines.append(
            "The reweighted segment model does not change the practice pick relative to the shipped roster ranking."
        )
    if plain_changed:
        lines.append(
            "It does change the pick relative to the unweighted segment model for " + ", ".join(plain_changed) + "."
        )
    else:
        lines.append("It also agrees with the unweighted segment model on every practice target.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
