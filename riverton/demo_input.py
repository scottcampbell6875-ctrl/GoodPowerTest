"""Turn text typed in the desk into a scoreable live bundle.

The files land in live/inbox. Scoring then writes the live run and leaves submissions alone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from riverton.config import MESSENGERS
from riverton.contracts import EVENT_COLUMNS, OPTION_COLUMNS
from riverton.paths import LIVE

CTAS = ("learn_more", "sign_up", "share", "attend_event")
EVENT_TYPES = (
    "price_spike",
    "outage",
    "misinformation_viral",
    "safety_incident",
    "policy_announcement",
)
SEVERITIES = (1, 2, 3)
MIN_MESSAGE_WORDS = 2
MAX_MESSAGE_WORDS = 160
MIN_INCIDENT_WORDS = 8


def _spoken(value: str) -> str:
    return " ".join(str(value or "").replace("\x00", " ").split())


def _words(text: str) -> list[str]:
    return [word for word in text.split() if any(character.isalnum() for character in word)]


def _choice(value: str, allowed: tuple[str, ...], label: str) -> str:
    raw = str(value or "").strip().lower()
    if raw in allowed:
        return raw
    raise ValueError(f"{label} must be one of {', '.join(allowed)}.")


def write_custom_bundle(
    text: str,
    messenger: str,
    cta: str,
    description: str = "",
    event_type: str = "policy_announcement",
    severity: int = 1,
    directory: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Write one typed message, and one typed incident when a description is provided."""
    spoken = _spoken(text)
    if not spoken:
        raise ValueError("Type a message first.")
    if len(_words(spoken)) < MIN_MESSAGE_WORDS:
        raise ValueError("Type a message of at least two words.")
    if len(spoken.split()) > MAX_MESSAGE_WORDS:
        raise ValueError("Keep the message under 160 words.")
    speaker = _choice(messenger, MESSENGERS, "Speaker")
    ask = _choice(cta, CTAS, "Ask")
    kind = _choice(event_type, EVENT_TYPES, "Kind")
    try:
        level = int(severity)
    except (TypeError, ValueError):
        level = 0
    if level not in SEVERITIES:
        raise ValueError("How serious must be limited, serious, or most serious.")
    incident = _spoken(description)
    if incident and len(_words(incident)) < MIN_INCIDENT_WORDS:
        raise ValueError("Describe what happened in a sentence, or leave that box blank.")
    inbox = Path(directory) if directory is not None else LIVE / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    messages_path = inbox / "messages.csv"
    events_path = inbox / "events.csv"
    options_path = inbox / "options.csv"
    pd.DataFrame(
        [
            {
                "message_id": "MSG-LIVE",
                "text": spoken,
                "messenger": speaker,
                "cta": ask,
                "word_count": len(spoken.split()),
            }
        ]
    ).to_csv(messages_path, index=False)
    if incident:
        pd.DataFrame(
            [
                {
                    "event_id": "EVT-LIVE",
                    "event_type": kind,
                    "severity": level,
                    "description": incident,
                }
            ]
        ).to_csv(events_path, index=False)
        pd.DataFrame(columns=list(OPTION_COLUMNS)).to_csv(options_path, index=False)
    else:
        pd.DataFrame(columns=list(EVENT_COLUMNS)).to_csv(events_path, index=False)
        pd.DataFrame(columns=list(OPTION_COLUMNS)).to_csv(options_path, index=False)
    return messages_path, events_path, options_path
