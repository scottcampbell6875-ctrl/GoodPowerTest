"""Content and respondent features.

Interaction columns are built after a person is paired with a piece of content,
so a new message file never has to contain residents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riverton.tags import tag_frame

PERSON_NUM = [
    "age",
    "income_band",
    "institutional_trust",
    "issue_concern",
    "cost_sensitivity",
    "peer_influence",
    "baseline_support",
]
PERSON_CAT = ["housing", "area", "education", "primary_media", "segment"]

MESSAGE_NUM = PERSON_NUM + [
    "word_count",
    "has_number",
    "flag_cost",
    "flag_climate",
    "flag_fairness",
    "flag_local",
    "flag_urgency",
    "flag_peer",
    "flag_evidence",
    "flag_accountability",
    "cost_x_flag",
    "peer_x_flag",
]
MESSAGE_CAT = PERSON_CAT + ["messenger", "cta", "segment_messenger", "segment_cta"]

EVENT_NUM = PERSON_NUM + [
    "severity",
    "response_hours_filled",
    "hours_missing",
    "log1p_hours",
    "word_count",
    "has_number",
    "flag_cost",
    "flag_climate",
    "flag_fairness",
    "flag_local",
    "flag_urgency",
    "flag_peer",
    "flag_evidence",
    "flag_accountability",
    "cost_x_flag",
    "peer_x_flag",
]
EVENT_CAT = PERSON_CAT + [
    "event_type",
    "messenger",
    "strategy",
    "tone",
    "segment_messenger",
    "segment_strategy",
    "segment_event",
]


def _flags(series: pd.Series) -> pd.DataFrame:
    text = series.fillna("").astype(str).str.lower()
    return pd.DataFrame(
        {
            "has_number": text.str.contains(r"\d", regex=True).astype(float),
            "flag_cost": text.str.contains(
                r"save|cost|bill|tax|fee|payment|financ", regex=True
            ).astype(float),
            "flag_climate": text.str.contains(
                r"climate|emission|carbon|clean air|cleaner", regex=True
            ).astype(float),
            "flag_fairness": text.str.contains(
                r"fair|equity|low-income|renter", regex=True
            ).astype(float),
            "flag_local": text.str.contains(
                r"local|riverton|neighbor|community", regex=True
            ).astype(float),
            "flag_urgency": text.str.contains(
                r"act now|delay|if we wait|urgent", regex=True
            ).astype(float),
            "flag_peer": text.str.contains(r"friend|neighbor|family", regex=True).astype(float),
            "flag_evidence": text.str.contains(
                r"data|evidence|study|research|source|facts|numbers", regex=True
            ).astype(float),
            "flag_accountability": text.str.contains(
                r"sorry|responsible|mistake|credit|fixing", regex=True
            ).astype(float),
        },
        index=series.index,
    )


def _as_category(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column not in frame.columns:
            continue
        frame[column] = frame[column].fillna("missing").astype(str).replace({"nan": "missing"})


def finalize_message(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["text"] = out["text"].fillna("").astype(str)
    if "word_count" not in out.columns or out["word_count"].isna().any():
        counted = out["text"].str.split().str.len().astype(float)
        out["word_count"] = out["word_count"].fillna(counted) if "word_count" in out.columns else counted
    out["word_count"] = out["word_count"].astype(float)
    flags = _flags(out["text"])
    for column in flags.columns:
        out[column] = flags[column]
    _as_category(out, ["housing", "area", "education", "primary_media", "segment", "messenger", "cta"])
    out["segment_messenger"] = out["segment"] + "|" + out["messenger"]
    out["segment_cta"] = out["segment"] + "|" + out["cta"]
    for column in MESSAGE_NUM:
        if column in {"cost_x_flag", "peer_x_flag"}:
            continue
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["cost_x_flag"] = out["cost_sensitivity"] * out["flag_cost"]
    out["peer_x_flag"] = out["peer_influence"] * out["flag_peer"]
    return out


def compose_event_text(response_text, description) -> str:
    response = "" if pd.isna(response_text) else str(response_text)
    if not response.strip():
        response = "No public statement was issued."
    described = "" if pd.isna(description) else str(description)
    if not described.strip():
        return response.strip()
    return described.strip() + "\n" + response.strip()


def finalize_event(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "response_text" in out.columns and "description" in out.columns:
        out["text"] = [
            compose_event_text(response, description)
            for response, description in zip(out["response_text"], out["description"])
        ]
    elif "text" not in out.columns:
        out["text"] = out.get("response_text", pd.Series("", index=out.index))
    out["text"] = pd.Series(out["text"], index=out.index).fillna("No public statement was issued.").astype(str)
    if "word_count" not in out.columns:
        out["word_count"] = out["text"].str.split().str.len().astype(float)
    else:
        out["word_count"] = out["word_count"].astype(float)
    out["hours_missing"] = out["response_hours"].isna().astype(float) if "response_hours" in out.columns else 0.0
    if "response_hours" in out.columns:
        out["response_hours_filled"] = out["response_hours"].fillna(0).astype(float)
    else:
        out["response_hours_filled"] = 0.0
        out["hours_missing"] = 1.0
    out["log1p_hours"] = np.where(out["hours_missing"] > 0, 0.0, np.log1p(out["response_hours_filled"]))
    if "strategy" not in out.columns or "tone" not in out.columns:
        tagged = tag_frame(out.assign(response_text=out["text"]))
        out["strategy"] = tagged["strategy"]
        out["tone"] = tagged["tone"]
    out["severity"] = out["severity"].astype(float)
    flags = _flags(out["text"])
    for column in flags.columns:
        out[column] = flags[column]
    _as_category(
        out,
        ["housing", "area", "education", "primary_media", "segment", "event_type", "messenger", "strategy", "tone"],
    )
    out["segment_messenger"] = out["segment"] + "|" + out["messenger"]
    out["segment_strategy"] = out["segment"] + "|" + out["strategy"]
    out["segment_event"] = out["segment"] + "|" + out["event_type"]
    for column in EVENT_NUM:
        if column in {"cost_x_flag", "peer_x_flag"}:
            continue
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["cost_x_flag"] = out["cost_sensitivity"] * out["flag_cost"]
    out["peer_x_flag"] = out["peer_influence"] * out["flag_peer"]
    return out


def message_training_frame(
    exposures: pd.DataFrame,
    respondents: pd.DataFrame,
    messages: pd.DataFrame,
) -> pd.DataFrame:
    labeled = respondents.loc[respondents["segment"].isin(["A", "B", "C"])].copy()
    frame = exposures.merge(labeled, on="respondent_id", how="inner")
    frame = frame.merge(messages, on="message_id", how="inner")
    return finalize_message(frame)


def event_training_frame(
    exposures: pd.DataFrame,
    respondents: pd.DataFrame,
    events: pd.DataFrame,
    options: pd.DataFrame,
) -> pd.DataFrame:
    labeled = respondents.loc[respondents["segment"].isin(["A", "B", "C"])].copy()
    tagged = tag_frame(options)
    frame = exposures.merge(labeled, on="respondent_id", how="inner")
    frame = frame.merge(tagged, on=["event_id", "option_id"], how="inner")
    frame = frame.merge(events, on="event_id", how="left")
    frame["text"] = [
        compose_event_text(response, description)
        for response, description in zip(frame["response_text"], frame["description"])
    ]
    return finalize_event(frame)


def labeled_people(respondents: pd.DataFrame) -> pd.DataFrame:
    people = respondents.loc[respondents["segment"].isin(["A", "B", "C"])].copy()
    keep = ["respondent_id", *PERSON_NUM, *PERSON_CAT]
    return people[keep].reset_index(drop=True)
