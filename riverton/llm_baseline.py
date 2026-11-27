"""Profile rubric.

Scores are hand rules from the segment descriptions and from keywords in the
text. They are not fit on exposures, and this module does not call a language
model. The cache replays those rules. The metric table names the result `profile`.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from riverton.paths import ARTIFACTS

_MESSAGE_MESSENGER = {
    "A": {"expert": 0.35, "official": 0.12, "utility": 0.10, "peer": 0.05, "celebrity": -0.20},
    "B": {"peer": 0.40, "expert": -0.05, "official": -0.25, "utility": -0.22, "celebrity": -0.18},
    "C": {"celebrity": 0.30, "peer": 0.08, "expert": 0.05, "official": 0.0, "utility": -0.08},
}
_EVENT_MESSENGER = {
    "A": {"expert": 0.25, "official": 0.15, "utility": 0.05, "peer": 0.0, "celebrity": -0.15, "none": -0.40},
    "B": {"peer": 0.35, "expert": -0.05, "official": -0.20, "utility": -0.25, "celebrity": -0.15, "none": -0.70},
    "C": {"celebrity": 0.15, "peer": 0.10, "expert": 0.05, "official": 0.05, "utility": -0.05, "none": -0.50},
}


def _clip(value: float) -> float:
    return float(np.clip(value, -1.5, 1.5))


def message_score(text: str, messenger: str, cta: str, segment: str) -> float:
    lowered = (text or "").lower()
    score = _MESSAGE_MESSENGER[segment].get(messenger, 0.0)
    has_number = any(character.isdigit() for character in lowered)
    if segment == "A":
        if has_number or any(word in lowered for word in ("save", "cost", "bill", "tax", "fee")):
            score += 0.15
        if cta == "learn_more":
            score += 0.05
    elif segment == "B":
        if any(word in lowered for word in ("neighbor", "friend", "community")):
            score += 0.12
        if any(word in lowered for word in ("mayor", "government", "tax")):
            score -= 0.08
    else:
        if any(word in lowered for word in ("climate", "fair", "emission", "renter")):
            score += 0.18
        if cta in {"share", "attend_event"}:
            score += 0.08
    return _clip(score)


def event_score(text: str, messenger: str, strategy: str, hours: float | None, segment: str) -> float:
    if strategy == "no_comment" or messenger == "none":
        return _EVENT_MESSENGER[segment]["none"]
    score = _EVENT_MESSENGER[segment].get(messenger, 0.0)
    if segment == "A":
        if strategy == "explain_with_data":
            score += 0.20
        elif strategy == "compensate":
            score += 0.10
    elif segment == "B":
        if strategy == "community_forum":
            score += 0.15
        elif strategy == "deflect":
            score -= 0.10
    else:
        if strategy in {"apologize_and_act", "community_forum"}:
            score += 0.10
        if any(word in (text or "").lower() for word in ("fair", "climate", "community")):
            score += 0.05
    if hours is not None and not (isinstance(hours, float) and np.isnan(hours)):
        if hours <= 4:
            score += 0.05
        elif hours >= 48:
            score -= 0.08
    return _clip(score)


def engaged_probability(score: float) -> float:
    return float(1.0 / (1.0 + np.exp(-2.5 * score)))


def attach_message_baseline(frame: pd.DataFrame) -> pd.DataFrame:
    scores = [
        message_score(text, messenger, cta, segment)
        for text, messenger, cta, segment in zip(
            frame["text"], frame["messenger"], frame["cta"], frame["segment"]
        )
    ]
    out = frame.copy()
    out["llm_support"] = scores
    out["llm_sentiment"] = np.clip(np.array(scores) / 3.0, -1, 1)
    out["llm_engaged"] = [engaged_probability(score) for score in scores]
    return out


def attach_event_baseline(frame: pd.DataFrame) -> pd.DataFrame:
    scores = [
        event_score(text, messenger, strategy, hours, segment)
        for text, messenger, strategy, hours, segment in zip(
            frame["text"],
            frame["messenger"],
            frame["strategy"],
            frame["response_hours"],
            frame["segment"],
        )
    ]
    out = frame.copy()
    out["llm_trust"] = scores
    out["llm_sentiment"] = np.clip(np.array(scores) / 3.0, -1, 1)
    out["llm_support"] = np.clip(np.array(scores) / 2.0, -1.5, 1.5)
    return out


def write_cache(message_frame: pd.DataFrame, event_frame: pd.DataFrame) -> None:
    messages = (
        message_frame.groupby(["message_id", "segment"], as_index=False)["llm_support"]
        .mean()
        .to_dict(orient="records")
    )
    events = (
        event_frame.groupby(["option_id", "segment"], as_index=False)["llm_trust"]
        .mean()
        .to_dict(orient="records")
    )
    payload = {"messages": messages, "events": events, "source": "segment_profiles_only"}
    (ARTIFACTS / "llm_baseline_cache.json").write_text(json.dumps(payload), encoding="utf-8")
