"""Turn segment predictions into rankings, picks, and trade-off sentences."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riverton.config import SEGMENTS, TARGETS, WEIGHTS

SHORTLIST_SIZES = (20, 40, 80, 120)
EMPTY_RANKING = "No messages to rank. Provide at least one message."


def require_messages(wide: pd.DataFrame) -> None:
    if wide is None or len(wide.index) == 0:
        raise ValueError(EMPTY_RANKING)


def require_rows(wide: pd.DataFrame, kind: str) -> None:
    if wide is None or len(wide.index) == 0:
        raise ValueError(f"No {kind} to rank. Provide at least one.")


def wide_scores(long_frame: pd.DataFrame, id_col: str, value_col: str) -> pd.DataFrame:
    wide = long_frame.pivot(index=id_col, columns="segment", values=value_col)
    missing = [segment for segment in SEGMENTS if segment not in wide.columns]
    if missing:
        raise ValueError(f"Predictions are missing segments: {missing}")
    for target, weights in WEIGHTS.items():
        wide[target] = sum(weights[segment] * wide[segment] for segment in SEGMENTS)
    return wide


def pick_table(wide: pd.DataFrame) -> pd.DataFrame:
    require_messages(wide)
    rows = [{"target": target, "message_id": wide[target].idxmax()} for target in TARGETS]
    return pd.DataFrame(rows)


def ranking_table(wide: pd.DataFrame, id_name: str) -> pd.DataFrame:
    if id_name == "message_id":
        require_messages(wide)
    else:
        require_rows(wide, "options" if id_name == "option_id" else "rows")
    rows = []
    columns = list(dict.fromkeys([*SEGMENTS, *TARGETS]))
    for column in columns:
        order = wide[column].sort_values(ascending=False)
        for rank, (item_id, score) in enumerate(order.items(), start=1):
            rows.append({id_name: item_id, "audience": column, "score": float(score), "rank": rank})
    return pd.DataFrame(rows)


def shortlist_ids(wide: pd.DataFrame, size: int) -> set:
    """Union of the top scores on A, A+B, and ALL."""
    keep: set = set()
    size = min(int(size), len(wide))
    for target in TARGETS:
        keep.update(wide[target].nlargest(size).index.tolist())
    return keep


def smallest_covering_k(wide: pd.DataFrame, winners: list, sizes: tuple[int, ...] = SHORTLIST_SIZES) -> int | None:
    """Smallest shortlist that still contains every full-ranking winner."""
    for size in sizes:
        keep = shortlist_ids(wide, size)
        if all(winner in keep for winner in winners):
            return min(int(size), len(wide))
    return None


def margin_bootstrap(wide: pd.DataFrame, residuals: dict, n_boot: int = 400, seed: int = 42) -> dict:
    """Interval for each submitted margin.

    Each draw adds one held-out message residual to every practice score.
    The residual is the out-of-fold error of the shipped model, resampled
    inside the segment. A negative draw means that draw would have picked
    a different message. This is a prediction check, not a causal effect.
    """
    require_messages(wide)
    if len(wide.index) < 2:
        return {
            target: {"flip_rate": 0.0, "low": float("nan"), "high": float("nan"), "comparable": False}
            for target in TARGETS
        }
    rng = np.random.default_rng(seed)
    pools = {}
    for segment in SEGMENTS:
        pool = np.asarray(residuals.get(segment, []), dtype=float)
        pool = pool[np.isfinite(pool)]
        pools[segment] = pool if len(pool) else np.array([0.0])
    ids = list(wide.index)
    base = {target: wide[target].idxmax() for target in TARGETS}
    segment_block = wide[list(SEGMENTS)].to_numpy(dtype=float)
    stored = {target: [] for target in TARGETS}
    flips = {target: 0 for target in TARGETS}
    for _ in range(n_boot):
        noise = np.column_stack(
            [rng.choice(pools[segment], size=len(ids), replace=True) for segment in SEGMENTS]
        )
        noisy = segment_block + noise
        for target in TARGETS:
            weights = np.array([WEIGHTS[target][segment] for segment in SEGMENTS])
            scores = noisy @ weights
            chosen_at = ids.index(base[target])
            others = np.delete(scores, chosen_at)
            if others.size == 0:
                continue
            margin = float(scores[chosen_at] - others.max())
            stored[target].append(margin)
            if margin < 0:
                flips[target] += 1
    result = {}
    for target in TARGETS:
        draws = np.asarray(stored[target], dtype=float)
        result[target] = {
            "flip_rate": flips[target] / n_boot,
            "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)),
            "comparable": True,
        }
    return result


def tradeoff_lines(wide: pd.DataFrame, error_sd: dict | None = None, residuals: dict | None = None) -> list[str]:
    require_messages(wide)
    comparable = len(wide.index) >= 2
    stats = margin_bootstrap(wide, residuals) if residuals and comparable else None
    lines = []
    for target in TARGETS:
        chosen = wide[target].idxmax()
        rest = wide[target].drop(index=chosen)
        costs = []
        for segment in SEGMENTS:
            best = wide[segment].idxmax()
            if best == chosen:
                costs.append(f"leads segment {segment} ({wide.loc[chosen, segment]:.3f})")
                continue
            gap = float(wide.loc[best, segment] - wide.loc[chosen, segment])
            costs.append(f"trails {best} by {gap:.3f} for segment {segment}")
        if rest.empty:
            line = (
                f"{target}: pick {chosen} with weighted score {wide.loc[chosen, target]:.3f}. "
                "It is the only message, so there is no runner-up. " + "; ".join(costs) + "."
            )
            lines.append(line)
            continue
        runner = rest.idxmax()
        margin = float(wide.loc[chosen, target] - wide.loc[runner, target])
        line = (
            f"{target}: pick {chosen} with weighted score {wide.loc[chosen, target]:.3f}, "
            f"{margin:.3f} ahead of {runner}. " + "; ".join(costs) + "."
        )
        if stats:
            payload = stats[target]
            line += (
                f" Grouped residual bootstrap, 400 draws: the pick flips in {payload['flip_rate']:.0%} of draws, "
                f"and the 95% interval for its margin is {payload['low']:.3f} to {payload['high']:.3f}."
            )
            if payload["flip_rate"] >= 0.05 or payload["low"] < 0:
                line += " The submission still uses the highest score."
        elif error_sd:
            threshold = sum(WEIGHTS[target][segment] * float(error_sd[segment]) for segment in SEGMENTS)
            if margin < threshold:
                line += (
                    f" The margin is smaller than the segment-weighted message-level error ({threshold:.3f}), "
                    "so the pick is unstable. The submission still uses the highest score."
                )
        lines.append(line)
    return lines
