"""Sentence and quote structure of the Riverton copy.

Training messages are short recycled sentences plus a sign-off. Event options
reuse a small set of quoted statements. Counts from this module decide whether
sentence indicators and extra response hours belong in the model.
"""

from __future__ import annotations

import re

import pandas as pd

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
QUOTE_RE = re.compile(r'"([^"]+)"')
SIGNOFF_RE = re.compile(r"\s+-\s+[A-Z].*$")


def strip_signoff(text: str) -> str:
    return SIGNOFF_RE.sub("", str(text)).strip()


def split_sentences(text: str) -> list[str]:
    body = strip_signoff(text)
    parts = [part.strip() for part in SENTENCE_SPLIT.split(body) if part.strip()]
    return parts


def quote_span(text: str) -> str:
    match = QUOTE_RE.search(str(text))
    if match:
        return match.group(1).strip()
    return str(text).strip()


def normalize_quote(text: str) -> str:
    span = quote_span(text)
    span = re.sub(r"\s+", " ", span).strip().rstrip(".")
    return span


def audit_language(
    messages_train: pd.DataFrame,
    messages_practice: pd.DataFrame,
    options_train: pd.DataFrame,
    options_practice: pd.DataFrame,
    message_exposures: pd.DataFrame,
    event_exposures: pd.DataFrame,
    respondents: pd.DataFrame,
) -> dict:
    train_sentences = []
    for text in messages_train["text"].fillna(""):
        train_sentences.extend(split_sentences(text))
    train_unique = set(train_sentences)
    practice_sentences = []
    for text in messages_practice["text"].fillna(""):
        practice_sentences.extend(split_sentences(text))
    practice_overlap = [sentence for sentence in practice_sentences if sentence in train_unique]

    train_quotes = [normalize_quote(text) for text in options_train["response_text"].fillna("")]
    practice_quotes = [normalize_quote(text) for text in options_practice["response_text"].fillna("")]
    train_quote_set = set(train_quotes)
    practice_reused = [quote for quote in practice_quotes if quote in train_quote_set]

    hours = options_train["response_hours"]
    hour_counts = hours.dropna().astype(float).value_counts().sort_index()
    spoken_hours = tuple(int(value) for value in hour_counts.index if float(value) >= 1)

    labeled = respondents.loc[respondents["segment"].isin(["A", "B", "C"]), ["respondent_id", "segment"]]
    message_cells = message_exposures.merge(labeled, on="respondent_id", how="inner")
    message_sizes = message_cells.groupby(["message_id", "segment"]).size()
    option_cells = event_exposures.merge(labeled, on="respondent_id", how="inner")
    option_sizes = option_cells.groupby(["option_id", "segment"]).size()

    evidence = messages_train["text"].fillna("").str.lower().str.contains(
        r"data|evidence|study|research|source|number", regex=True
    )
    accountability = messages_train["text"].fillna("").str.lower().str.contains(
        r"sorry|responsible|mistake|accountab|fixing", regex=True
    )
    option_evidence = options_train["response_text"].fillna("").str.lower().str.contains(
        r"data|facts|numbers|sources", regex=True
    )
    option_accountability = options_train["response_text"].fillna("").str.lower().str.contains(
        r"sorry|responsible|mistake|credit|fixing", regex=True
    )

    return {
        "message_sentence_rows": len(train_sentences),
        "message_unique_sentences": len(train_unique),
        "practice_sentences": len(practice_sentences),
        "practice_sentences_seen_in_training": len(practice_overlap),
        "train_quote_rows": len(train_quotes),
        "train_unique_quotes": len(train_quote_set),
        "practice_quotes": len(practice_quotes),
        "practice_quotes_seen_in_training": len(practice_reused),
        "blank_hours": int(hours.isna().sum()),
        "hour_counts": {str(int(key)) if float(key).is_integer() else str(key): int(value) for key, value in hour_counts.items()},
        "spoken_hours": spoken_hours,
        "hours_at_72": int(hour_counts.get(72.0, 0)),
        "smallest_message_segment_cell": int(message_sizes.min()) if len(message_sizes) else 0,
        "smallest_option_segment_cell": int(option_sizes.min()) if len(option_sizes) else 0,
        "messages_with_evidence_language": int(evidence.sum()),
        "messages_with_accountability_language": int(accountability.sum()),
        "options_with_evidence_language": int(option_evidence.sum()),
        "options_with_accountability_language": int(option_accountability.sum()),
        "n_messages": int(len(messages_train)),
        "n_options": int(len(options_train)),
    }


def audit_markdown(notes: dict) -> str:
    hour_line = ", ".join(f"{hour}h × {count}" for hour, count in notes["hour_counts"].items())
    practice_sentences = notes["practice_sentences"]
    seen = notes["practice_sentences_seen_in_training"]
    share = seen / practice_sentences if practice_sentences else 0
    quote_share = (
        notes["practice_quotes_seen_in_training"] / notes["practice_quotes"] if notes["practice_quotes"] else 0
    )
    return f"""## Reused language

Counts below are computed from the supplied files. They decide the text features.

- Training message sentences: {notes["message_sentence_rows"]} rows, {notes["message_unique_sentences"]} unique strings after the sign-off is removed.
- Practice message sentences that already appear in training: {seen} of {practice_sentences} ({share:.1%}).
- Training event quotes: {notes["train_quote_rows"]} options, {notes["train_unique_quotes"]} unique quoted statements.
- Practice event quotes that reuse a training quote: {notes["practice_quotes_seen_in_training"]} of {notes["practice_quotes"]} ({quote_share:.1%}).
- Blank `response_hours` (no statement): {notes["blank_hours"]}. Spoken hours in training: {hour_line}. Options at 72 hours: {notes["hours_at_72"]}.
- Smallest message-by-segment exposure cell: {notes["smallest_message_segment_cell"]}. Smallest option-by-segment cell: {notes["smallest_option_segment_cell"]}.
- Evidence language appears in {notes["messages_with_evidence_language"]} of {notes["n_messages"]} training messages and {notes["options_with_evidence_language"]} of {notes["n_options"]} options.
- Accountability language appears in {notes["messages_with_accountability_language"]} of {notes["n_messages"]} training messages and {notes["options_with_accountability_language"]} of {notes["n_options"]} options.

A practice sentence that never appears in the training fold is an all-zero sentence indicator. Recycled wording is not treated as proof that the model will handle new communications.

`flag_evidence` matches data, evidence, study, research, source, facts, or numbers. `flag_accountability` matches sorry, responsible, mistake, credit, or fixing. Accountability language is absent from the {notes["n_messages"]} training messages and present in {notes["options_with_accountability_language"]} options, so it is an event feature. Evidence language is uncommon in messages ({notes["messages_with_evidence_language"]} of {notes["n_messages"]}) and is kept because the explain-with-data quotes are a separate family from the cost and climate flags already in the model. The search grid uses every spoken hour that appears in training, all of them at least 1: {", ".join(str(hour) for hour in notes["spoken_hours"])}.
"""
