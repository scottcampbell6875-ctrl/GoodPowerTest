"""Load the Riverton tables and apply the quality register."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from riverton import quality
from riverton.contracts import validate_events, validate_messages, validate_options
from riverton.language import audit_language, audit_markdown
from riverton.paths import DATA, REPORTS
from riverton.tags import tag_frame


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_training(data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    root = Path(data_dir) if data_dir else DATA
    respondents_raw = _read(root / "respondents.csv")
    messages = validate_messages(_read(root / "messages_train.csv"), "messages_train")
    events = validate_events(_read(root / "events_train.csv"), "events_train")
    options = validate_options(_read(root / "event_options_train.csv"), "event_options_train")
    message_exposures_raw = _read(root / "message_exposures.csv")
    event_exposures_raw = _read(root / "event_exposures.csv")

    respondents, respondent_notes = quality.clean_respondents(respondents_raw)
    message_exposures, message_notes = quality.clean_message_exposures(message_exposures_raw)
    event_exposures, event_notes = quality.clean_event_exposures(event_exposures_raw)

    targeting = quality.targeting_tables(message_exposures, respondents, messages)
    tagged_options = tag_frame(options)
    event_view = event_exposures.merge(
        respondents.loc[respondents["segment"].notna(), ["respondent_id", "segment"]],
        on="respondent_id",
        how="inner",
    ).merge(tagged_options[["option_id", "messenger"]], on="option_id", how="left")
    event_balance = (
        pd.crosstab(event_view["messenger"], event_view["segment"], normalize="columns")
        .reset_index()
    )
    language_section = ""
    practice_messages = root / "messages_practice.csv"
    practice_options = root / "event_options_practice.csv"
    if practice_messages.exists() and practice_options.exists():
        language_notes = audit_language(
            messages,
            _read(practice_messages),
            options,
            _read(practice_options),
            message_exposures,
            event_exposures,
            respondents,
        )
        language_section = audit_markdown(language_notes)
        (REPORTS / "language_audit.json").write_text(
            json.dumps(language_notes, indent=2),
            encoding="utf-8",
        )
    quality.write_quality_report(
        REPORTS / "data_quality.md",
        respondent_notes,
        message_notes,
        event_notes,
        targeting,
        event_balance,
        language_section,
    )
    return {
        "respondents": respondents,
        "messages": messages,
        "message_exposures": message_exposures,
        "events": events,
        "options": tagged_options,
        "event_exposures": event_exposures,
    }


def load_score_bundle(messages_path: Path, events_path: Path, options_path: Path) -> dict[str, pd.DataFrame]:
    messages = validate_messages(pd.read_csv(messages_path), messages_path.name)
    events = validate_events(pd.read_csv(events_path), events_path.name)
    options = validate_options(pd.read_csv(options_path), options_path.name)
    missing_events = set(options["event_id"]) - set(events["event_id"])
    if missing_events:
        raise ValueError(f"Options refer to unknown events: {sorted(missing_events)}")
    return {"messages": messages, "events": events, "options": options}
