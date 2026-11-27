"""Data-quality register and the treatments applied before modeling."""

from __future__ import annotations

import pandas as pd

SENTINEL_SENTIMENT = 9.99
SENTINEL_SUPPORT = -99.0


def clean_respondents(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    duplicate_rows = int(frame["respondent_id"].duplicated().sum())
    cleaned = frame.drop_duplicates("respondent_id", keep="first").copy()
    cleaned["segment"] = cleaned["segment"].where(cleaned["segment"].isin(["A", "B", "C"]))
    notes = {
        "respondent_rows_raw": int(len(frame)),
        "respondent_duplicate_rows_removed": duplicate_rows,
        "respondent_rows": int(len(cleaned)),
        "unlabeled": int(cleaned["segment"].isna().sum()),
        "labeled": {
            segment: int((cleaned["segment"] == segment).sum()) for segment in ("A", "B", "C")
        },
        "missing_by_column": {
            column: int(cleaned[column].isna().sum())
            for column in cleaned.columns
            if column != "respondent_id"
        },
    }
    return cleaned, notes


def clean_message_exposures(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    keys = ["respondent_id", "message_id"]
    duplicate_rows = int(frame.duplicated(keys).sum())
    cleaned = frame.drop_duplicates(keys, keep="first").copy()
    sentiment_bad = cleaned["sentiment"] >= 1.5
    support_bad = cleaned["support_change"] <= -10
    notes = {
        "message_exposure_rows_raw": int(len(frame)),
        "message_exposure_duplicate_rows_removed": duplicate_rows,
        "sentiment_sentinels": int(sentiment_bad.sum()),
        "support_sentinels": int(support_bad.sum()),
        "comments": int(cleaned["comment"].notna().sum()) if "comment" in cleaned.columns else 0,
    }
    cleaned.loc[sentiment_bad, "sentiment"] = pd.NA
    cleaned.loc[support_bad, "support_change"] = pd.NA
    return cleaned, notes


def clean_event_exposures(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cleaned = frame.copy()
    notes = {
        "event_exposure_rows": int(len(cleaned)),
        "event_duplicate_keys": int(cleaned.duplicated(["respondent_id", "event_id", "option_id"]).sum()),
        "comments": int(cleaned["comment"].notna().sum()) if "comment" in cleaned.columns else 0,
    }
    return cleaned, notes


def targeting_tables(
    exposures: pd.DataFrame,
    respondents: pd.DataFrame,
    messages: pd.DataFrame,
) -> pd.DataFrame:
    labeled = respondents.loc[respondents["segment"].notna(), ["respondent_id", "segment"]]
    frame = exposures.merge(labeled, on="respondent_id", how="inner")
    frame = frame.merge(messages[["message_id", "messenger", "cta"]], on="message_id", how="left")
    counts = pd.crosstab(frame["messenger"], frame["segment"], normalize="columns")
    counts.index.name = "messenger"
    return counts.reset_index()


def write_quality_report(
    path,
    respondent_notes: dict,
    message_notes: dict,
    event_notes: dict,
    targeting: pd.DataFrame,
    event_balance: pd.DataFrame,
    language_section: str = "",
) -> None:
    missing = respondent_notes["missing_by_column"]
    missing_lines = "\n".join(
        f"- `{column}`: {count}" for column, count in missing.items() if count
    )
    labeled = respondent_notes["labeled"]
    text = f"""# Data quality register

Treatments below are applied before any model is fit. Imputation of remaining demographic gaps happens inside each training fold (median for numbers, a fixed `missing` level for categories), so the fill values are not learned from held-out messages or events.

## Respondents

- Raw rows: {respondent_notes["respondent_rows_raw"]}. Exact duplicate ids removed: {respondent_notes["respondent_duplicate_rows_removed"]}. Rows kept: {respondent_notes["respondent_rows"]}.
- Labeled roster used for supervised learning and for population averages: A {labeled["A"]}, B {labeled["B"]}, C {labeled["C"]}.
- Unlabeled residents, held out of supervised labels and used only in the stretch task: {respondent_notes["unlabeled"]}.
- Remaining missing values after de-duplication:

{missing_lines}

## Message exposures

- Raw rows: {message_notes["message_exposure_rows_raw"]}. Exact duplicate `(respondent_id, message_id)` rows removed: {message_notes["message_exposure_duplicate_rows_removed"]}.
- Sentiment values at or above 1.5 (the sentinel is 9.99; real sentiment stays inside -1 to 1) set to missing: {message_notes["sentiment_sentinels"]}.
- `support_change` values at or below -10 (the sentinel is -99) set to missing: {message_notes["support_sentinels"]}.
- Free-text comments kept for examples only: {message_notes["comments"]}. They are too sparse to be a training label.

## Event exposures

- Rows: {event_notes["event_exposure_rows"]}. Duplicate keys: {event_notes["event_duplicate_keys"]}.
- Comments: {event_notes["comments"]}.
- `response_hours` is blank exactly when no statement was issued. The model sees hours 0 plus an explicit missingness flag, so silence is not filled with a typical delay.

## Targeting

Messages were not assigned evenly. The table is the share of each segment's message exposures by messenger. Celebrity copy is under-shown to segment B. Event messengers, in the second table, are close to balanced. Estimates of a messenger effect that use only the exposed sample can still be tilted. Scores used for decisions are the mean prediction over the full labeled roster of the segment, which is the audience a broadcast would reach.

### Message messenger mix (column shares)

{targeting.to_csv(index=False)}

### Event messenger mix (column shares)

{event_balance.to_csv(index=False)}

{language_section}
"""
    path.write_text(text, encoding="utf-8")
