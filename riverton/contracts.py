"""Input and submission schemas.

Validation is fail-closed: a live file with the wrong columns or an illegal
event design stops the run before any score is written.
"""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from riverton.config import MESSENGERS, SEGMENTS, STRATEGIES, TARGETS, TONES

MESSAGE_COLUMNS = ["message_id", "text", "messenger", "cta", "word_count"]
EVENT_COLUMNS = ["event_id", "event_type", "severity", "description"]
OPTION_COLUMNS = ["event_id", "option_id", "response_text", "messenger", "response_hours"]
RESPONDENT_COLUMNS = [
    "respondent_id",
    "segment",
    "age",
    "housing",
    "area",
    "income_band",
    "education",
    "institutional_trust",
    "issue_concern",
    "cost_sensitivity",
    "peer_influence",
    "primary_media",
    "baseline_support",
]

MESSAGE_PREDICTION_COLUMNS = ["message_id", "segment", "pred_support_change"]
MESSAGE_PICK_COLUMNS = ["target", "message_id"]
EVENT_PREDICTION_COLUMNS = ["option_id", "segment", "pred_trust_change"]
EVENT_DESIGN_COLUMNS = [
    "event_id",
    "target",
    "strategy",
    "messenger",
    "tone",
    "response_hours",
    "response_text",
]
CLUSTER_COLUMNS = ["respondent_id", "assigned_segment"]


class SchemaError(ValueError):
    """Raised when a file does not match the data dictionary."""


def _require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SchemaError(f"{name} is missing columns: {', '.join(missing)}")


def validate_messages(frame: pd.DataFrame, name: str = "messages") -> pd.DataFrame:
    _require_columns(frame, MESSAGE_COLUMNS, name)
    if frame.empty:
        raise SchemaError(f"{name} has no messages. Provide at least one message.")
    if frame["message_id"].duplicated().any():
        raise SchemaError(f"{name} has duplicate message_id values")
    if frame["text"].isna().any() or frame["text"].astype(str).str.strip().eq("").any():
        raise SchemaError(f"{name} has an empty message text")
    return frame


def validate_events(frame: pd.DataFrame, name: str = "events") -> pd.DataFrame:
    _require_columns(frame, EVENT_COLUMNS, name)
    if frame["event_id"].duplicated().any():
        raise SchemaError(f"{name} has duplicate event_id values")
    if frame["description"].isna().any():
        raise SchemaError(f"{name} has an empty event description")
    return frame


def validate_options(frame: pd.DataFrame, name: str = "options") -> pd.DataFrame:
    _require_columns(frame, OPTION_COLUMNS, name)
    if frame["option_id"].duplicated().any():
        raise SchemaError(f"{name} has duplicate option_id values")
    if frame["event_id"].isna().any():
        raise SchemaError(f"{name} has a blank event_id")
    return frame


def _finite_number(value: float, label: str) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


class MessagePrediction(BaseModel):
    message_id: str
    segment: str
    pred_support_change: float

    @field_validator("segment")
    @classmethod
    def segment_ok(cls, value: str) -> str:
        if value not in SEGMENTS:
            raise ValueError(f"segment must be one of {SEGMENTS}")
        return value

    @field_validator("pred_support_change")
    @classmethod
    def finite(cls, value: float) -> float:
        return _finite_number(value, "pred_support_change")


class MessagePick(BaseModel):
    target: str
    message_id: str

    @field_validator("target")
    @classmethod
    def target_ok(cls, value: str) -> str:
        if value not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        return value


class EventPrediction(BaseModel):
    option_id: str
    segment: str
    pred_trust_change: float

    @field_validator("segment")
    @classmethod
    def segment_ok(cls, value: str) -> str:
        if value not in SEGMENTS:
            raise ValueError(f"segment must be one of {SEGMENTS}")
        return value

    @field_validator("pred_trust_change")
    @classmethod
    def finite(cls, value: float) -> float:
        return _finite_number(value, "pred_trust_change")


class EventDesign(BaseModel):
    event_id: str
    target: str
    strategy: str
    messenger: str
    tone: str
    response_hours: float | None = None
    response_text: str = Field(min_length=1)

    @field_validator("target")
    @classmethod
    def target_ok(cls, value: str) -> str:
        if value not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        return value

    @field_validator("strategy")
    @classmethod
    def strategy_ok(cls, value: str) -> str:
        if value not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        return value

    @model_validator(mode="after")
    def silence_rules(self) -> "EventDesign":
        if self.strategy == "no_comment":
            if self.messenger != "none" or self.tone != "none":
                raise ValueError("no_comment requires messenger none and tone none")
            if self.response_hours is not None and not (
                isinstance(self.response_hours, float) and math.isnan(self.response_hours)
            ):
                raise ValueError("no_comment requires blank response_hours")
            return self
        if self.messenger not in MESSENGERS:
            raise ValueError(f"messenger must be one of {MESSENGERS}")
        if self.tone not in TONES:
            raise ValueError(f"tone must be one of {TONES}")
        if self.response_hours is None or (
            isinstance(self.response_hours, float) and math.isnan(self.response_hours)
        ):
            raise ValueError("response_hours is required when a statement is issued")
        if float(self.response_hours) < 1:
            raise ValueError("response_hours must be >= 1")
        return self


class ClusterAssignment(BaseModel):
    respondent_id: str
    assigned_segment: str

    @field_validator("assigned_segment")
    @classmethod
    def segment_ok(cls, value: str) -> str:
        if value not in {"A", "B", "C", "NEW"}:
            raise ValueError("assigned_segment must be A, B, C, or NEW")
        return value


def _validate_rows(frame: pd.DataFrame, columns: list[str], model: type[BaseModel], name: str) -> None:
    _require_columns(frame, columns, name)
    records = frame[columns].to_dict(orient="records")
    for index, record in enumerate(records):
        cleaned = {}
        for key, value in record.items():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                cleaned[key] = None
            else:
                cleaned[key] = value
        try:
            model.model_validate(cleaned)
        except Exception as exc:  # pydantic.ValidationError
            raise SchemaError(f"{name} row {index} is invalid: {exc}") from exc


def validate_message_predictions(frame: pd.DataFrame) -> None:
    _validate_rows(frame, MESSAGE_PREDICTION_COLUMNS, MessagePrediction, "message_predictions")


def validate_message_picks(frame: pd.DataFrame) -> None:
    _validate_rows(frame, MESSAGE_PICK_COLUMNS, MessagePick, "message_picks")
    targets = list(frame["target"])
    if targets != ["A", "A+B", "ALL"]:
        raise SchemaError("message_picks must contain A, A+B, and ALL in that order")


def validate_event_predictions(frame: pd.DataFrame) -> None:
    _validate_rows(frame, EVENT_PREDICTION_COLUMNS, EventPrediction, "event_option_predictions")


def validate_event_designs(frame: pd.DataFrame) -> None:
    _validate_rows(frame, EVENT_DESIGN_COLUMNS, EventDesign, "event_designs")


def validate_clusters(frame: pd.DataFrame) -> None:
    _validate_rows(frame, CLUSTER_COLUMNS, ClusterAssignment, "cluster_assignments")


def assert_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    _require_columns(frame, list(columns), name)
