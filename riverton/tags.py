"""Strategy and tone tags for public responses.

The reviewed tagger is the feature used in training. The naive tagger is the
first-pass labeler that the review caught: it treats any denial as deflect,
including statements whose operative offer is a bill credit.
"""

from __future__ import annotations

import pandas as pd

CREDIT = (
    "bill credit",
    "automatic credit",
    "one-time credit",
    "goodwill gesture",
)
APOLOGY = (
    "truly sorry",
    "we made a mistake",
    "corrective actions",
    "regret the inconvenience",
    "fixing it",
    "we're fixing it",
)
FORUM = (
    "open community meeting",
    "public q&a",
    "hold a meeting",
    "hear from you directly",
)
EXPLAIN = (
    "here are the facts",
    "with the numbers",
    "full breakdown",
    "data clearly",
    "with data and sources",
)
DEFLECT = (
    "not responsible",
    "not at fault",
    "outside the program",
    "external factors",
    "factors beyond the program",
    "despite what some",
    "operating as designed",
)
EMPATHETIC = (
    "sorry",
    "understand the burden",
    "worrying",
    "frustration",
    "deserved better",
    "regret",
)
DEFENSIVE = (
    "not responsible",
    "simply wrong",
    "not at fault",
    "outside the program",
    "external factors",
    "despite what some",
    "operating as designed",
)


def _has(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def tone_of(text: str, strategy: str) -> str:
    if strategy == "no_comment":
        return "none"
    empathetic = _has(text, EMPATHETIC)
    defensive = _has(text, DEFENSIVE)
    if empathetic and defensive:
        if "not at fault" in text or "not responsible" in text or "despite what some" in text:
            return "defensive"
        return "empathetic"
    if empathetic:
        return "empathetic"
    if defensive:
        return "defensive"
    return "factual"


def tag_reviewed(text: str, messenger: str) -> tuple[str, str]:
    """Human-reviewed priority: the action offered outranks a denial clause."""
    raw = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    lowered = raw.lower()
    if messenger == "none" or "no public statement" in lowered:
        return "no_comment", "none"
    if _has(lowered, CREDIT):
        strategy = "compensate"
    elif _has(lowered, APOLOGY):
        strategy = "apologize_and_act"
    elif _has(lowered, FORUM):
        strategy = "community_forum"
    elif _has(lowered, EXPLAIN):
        strategy = "explain_with_data"
    elif _has(lowered, DEFLECT):
        strategy = "deflect"
    else:
        strategy = "explain_with_data"
    return strategy, tone_of(lowered, strategy)


def tag_naive(text: str, messenger: str) -> tuple[str, str]:
    """First-pass tagger. Denial words win, even when the statement offers a credit."""
    raw = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    lowered = raw.lower()
    if messenger == "none" or "no public statement" in lowered:
        return "no_comment", "none"
    if _has(lowered, DEFLECT):
        strategy = "deflect"
    elif _has(lowered, CREDIT):
        strategy = "compensate"
    elif _has(lowered, APOLOGY):
        strategy = "apologize_and_act"
    elif _has(lowered, FORUM):
        strategy = "community_forum"
    elif _has(lowered, EXPLAIN):
        strategy = "explain_with_data"
    else:
        strategy = "explain_with_data"
    return strategy, tone_of(lowered, strategy)


def tag_frame(frame: pd.DataFrame, text_col: str = "response_text") -> pd.DataFrame:
    tagged = frame.copy()
    pairs = [
        tag_reviewed(text, messenger)
        for text, messenger in zip(tagged[text_col], tagged["messenger"])
    ]
    tagged["strategy"] = [pair[0] for pair in pairs]
    tagged["tone"] = [pair[1] for pair in pairs]
    naive = [
        tag_naive(text, messenger)
        for text, messenger in zip(tagged[text_col], tagged["messenger"])
    ]
    tagged["naive_strategy"] = [pair[0] for pair in naive]
    tagged["naive_tone"] = [pair[1] for pair in naive]
    return tagged


def disagreement_rows(frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame if "strategy" in frame.columns else tag_frame(frame)
    mask = tagged["strategy"] != tagged["naive_strategy"]
    return tagged.loc[mask].copy()
