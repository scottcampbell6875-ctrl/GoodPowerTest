"""Search fact-constrained statements and score the text that would be published.

Facts come from the whole event description, not its first sentence. A statement
is dropped when it adds a promise the description does not support, omits a cause
the description assigns, or announces a meeting the description does not.
"""

from __future__ import annotations

from collections import Counter

import re

import pandas as pd

from riverton.config import HOURS, MESSENGERS, STRATEGIES, TONES
from riverton.language import normalize_quote
from riverton.paths import DATA
from riverton.tags import tag_frame, tag_reviewed

VOICES = {
    "expert": "Dr. Lena Ortiz, the program's independent energy advisor,",
    "peer": "Maria Alvarez, a resident volunteer with the program,",
    "official": "Mayor Patel's office",
    "celebrity": "Jordan Reyes, an actor and Riverton native,",
    "utility": "Riverton Electric & Gas",
}

BODIES = {
    ("apologize_and_act", "empathetic"): "We're truly sorry. You deserved better, and we're fixing it. {fact}.",
    ("apologize_and_act", "factual"): "We made a mistake. Three corrective actions are now underway. {fact}.",
    ("apologize_and_act", "defensive"): "We're fixing it. Claims that nothing is being done are simply wrong. {fact}.",
    ("explain_with_data", "empathetic"): "We know this is worrying. Here are the facts, with the numbers, so you can judge for yourself. {fact}.",
    ("explain_with_data", "factual"): "Here is a full breakdown of what happened, with data and sources. {fact}.",
    ("explain_with_data", "defensive"): "The data clearly shows what happened, despite what some are saying. {fact}.",
    ("compensate", "empathetic"): "We understand the burden this puts on families, so every affected household will receive a bill credit. {fact}.",
    ("compensate", "factual"): "Affected customers will receive an automatic credit on their next statement. No action is needed. {fact}.",
    ("compensate", "defensive"): "Claims that nothing is being done are simply wrong. Every affected household will receive a bill credit. {fact}.",
    ("community_forum", "empathetic"): "We understand the burden this puts on families. We want to hear from you directly at an open community meeting. {fact}.",
    ("community_forum", "factual"): "A public Q&A session will be held at the library. Engineers will answer questions. {fact}.",
    ("community_forum", "defensive"): "We will hold a meeting to clear up the misunderstandings that have spread. Claims otherwise are simply wrong. {fact}.",
    ("deflect", "empathetic"): "We share your frustration, but this situation is the result of factors outside the program's control. {fact}.",
    ("deflect", "factual"): "Factors beyond the program account for this event. {fact}.",
    ("deflect", "defensive"): "The program is not responsible for this. Claims otherwise are simply wrong. {fact}.",
}


def description_sentences(description: str) -> list[str]:
    """Every sentence, including a cause that is not in the opening sentence."""
    text = str(description or "").replace('"', "").strip()
    parts = re.split(r"(?<=[.!])\s+", text)
    return [part.strip().rstrip(".").strip() for part in parts if part.strip()]


def extract_facts(description: str, event_type: str = "", severity: str | int | None = None) -> dict:
    """Structured reading of the description. Compensation stays unknown unless the text authorizes it."""
    sentences = description_sentences(description)
    lowered = str(description or "").lower()
    cause = next(
        (
            sentence
            for sentence in sentences
            if any(token in sentence.lower() for token in ("caused", "knocked out", "overheated", "falsely", "will require"))
        ),
        sentences[0] if sentences else "",
    )
    impact = next((sentence for sentence in sentences if re.search(r"\d", sentence)), "")
    program_cause = any(
        token in lowered
        for token in ("made by the clean power", "installed by the program", "billing-system change", "billing system change")
    ) and any(token in lowered for token in ("caused", "overheated", "spike"))
    return {
        "sentences": sentences,
        "cause": cause,
        "responsibility": "program" if program_cause else "not assigned to the program",
        "impact": impact,
        "severity": "" if severity is None else str(severity),
        "compensation": "authorized" if description_authorizes_payment(lowered) else "unknown",
        "false_claim": "falsely" in lowered or "false claim" in lowered or event_type == "misinformation_viral",
        "event_type": event_type,
    }


def fact_clause(description: str) -> str:
    """All descriptive sentences, so a later sentence that assigns responsibility is not dropped."""
    return ". ".join(description_sentences(description))


MEETING_MARKERS = (
    "community meeting",
    "open community",
    "hear from you",
    "public q&a",
    "q&a session",
    "hold a meeting",
    "join us",
    "library",
)


def allowed_strategies(event_type: str, description: str) -> set[str]:
    """Drop statements that deny a cause the description assigns to the program."""
    text = (description or "").lower()
    if event_type == "misinformation_viral" or "falsely" in text:
        return {"explain_with_data", "no_comment"}
    if event_type == "policy_announcement":
        return {"explain_with_data", "community_forum", "no_comment"}
    caused_markers = (
        "made by the clean power",
        "installed by the program",
        "billing-system",
        "caused the spike",
    )
    program_caused = any(marker in text for marker in caused_markers)
    if program_caused or (
        event_type in {"safety_incident", "price_spike"}
        and "program" in text
        and ("caused" in text or "installed" in text)
    ):
        return {"apologize_and_act", "explain_with_data", "compensate", "community_forum", "no_comment"}
    return set(STRATEGIES)


PAYMENT_MARKERS = ("credit", "refund", "reimburs", "automatic payment")
PAYMENT_AUTHORIZATION = ("credit", "refund", "compensat", "reimburs")
PLACE_MARKERS = ("library",)
ACTION_COUNT_MARKERS = ("three corrective", "corrective actions are now")
REOPEN_MARKERS = ("reopen", "reopening")
SAFE_MARKERS = ("site is safe", "safe to return", "safe to reopen")
EQUIPMENT_MARKERS = ("equipment failure", "equipment failed", "our equipment")
FIGURE_PROMISES = (
    "with the numbers",
    "with data and sources",
    "full breakdown",
    "data clearly shows",
    "data shows",
)
STEP_PROMISES = ("concrete steps", "corrective action")
LISTED_ACTION_MARKERS = (" step", "steps", "repair", "replace", "restore", "crew will", "we will fix")
DENIAL_MARKERS = (
    "not responsible",
    "not at fault",
    "outside the program",
    "factors beyond",
    "factors outside",
)


def description_authorizes_payment(description: str) -> bool:
    text = (description or "").lower()
    return any(marker in text for marker in PAYMENT_AUTHORIZATION)


def _claim_text(statement: str) -> str:
    """The published claim, without the leading delay.

    "1 hour after" is a timestamp. It does not count as the figure a statement promised.
    """
    return re.sub(r"^\s*\d+\s+hours?\s+after\b", "", statement or "", count=1, flags=re.IGNORECASE)


def forbidden_reason(statement: str, description: str, event_type: str) -> str | None:
    """Return why a finished statement cannot be published, or None when it can."""
    text = (statement or "").lower()
    described = (description or "").lower()
    claim = _claim_text(text)
    if any(marker in text for marker in PAYMENT_MARKERS) and not description_authorizes_payment(described):
        return "the description does not authorize a payment or credit"
    if any(marker in text for marker in PLACE_MARKERS) and not any(marker in described for marker in PLACE_MARKERS):
        return "the statement invents a place"
    if any(marker in text for marker in ACTION_COUNT_MARKERS) and not any(
        marker in described for marker in ACTION_COUNT_MARKERS
    ):
        return "the statement invents a count of corrective actions"
    if any(marker in text for marker in REOPEN_MARKERS) and not any(marker in described for marker in REOPEN_MARKERS):
        return "the statement invents a reopening time"
    if any(marker in text for marker in SAFE_MARKERS) and not any(marker in described for marker in SAFE_MARKERS):
        return "the statement declares the site safe"
    if any(marker in text for marker in EQUIPMENT_MARKERS) and not any(
        marker in described for marker in EQUIPMENT_MARKERS
    ):
        return "the statement admits an equipment failure the description does not state"
    if "deflect" not in allowed_strategies(event_type, description) and any(marker in text for marker in DENIAL_MARKERS):
        return "the statement denies a cause the description assigns to the program"
    if any(marker in claim for marker in FIGURE_PROMISES) and re.search(r"\d", claim) is None:
        return "the statement promises figures but does not include a number"
    if any(marker in text for marker in STEP_PROMISES) and not any(
        marker in described for marker in LISTED_ACTION_MARKERS
    ):
        return "the statement promises corrective actions the description does not list"
    facts = extract_facts(description, event_type)
    if "billing" in described and "billing" not in claim:
        return "the statement omits the billing-system change that caused this"
    if "installed by the program" in described and "installed by the program" not in claim:
        return "the statement omits that the program installed the unit"
    if facts["false_claim"] and "false" not in claim:
        return "the statement does not say the claim is false"
    if any(marker in claim for marker in MEETING_MARKERS) and not any(
        marker in described for marker in ("meeting", "library", "forum", "q&a")
    ):
        return "the statement announces a meeting the description does not"
    if event_type in {"outage", "safety_incident"} and not any(
        marker in claim for marker in ("sorry", "hard", "concern", "worry", "understand")
    ):
        return "the statement does not acknowledge the people affected"
    return None


def _spoken_facts(description: str) -> str:
    sentences = [
        sentence
        for sentence in description_sentences(description)
        if "local media" not in sentence.lower() and "most serious incident" not in sentence.lower()
    ]
    return ". ".join(sentences or description_sentences(description))


def grounded_bodies(description: str, event_type: str) -> list[str]:
    """Statements built from the extracted facts. They add no compensation, place, or meeting."""
    spoken = _spoken_facts(description)
    if not spoken:
        return []
    lowered = spoken.lower()
    if "billing" in lowered:
        return [
            "We understand how concerning this is for households. "
            f"{spoken}. We acknowledge our responsibility.",
            f"{spoken}. We acknowledge our responsibility, and residents deserve a clear explanation.",
        ]
    if "knocked out" in lowered or event_type == "outage":
        return [
            f"We are sorry for the households who lost power. {spoken}.",
            f"We understand how hard these hours without power are. {spoken}.",
        ]
    if "falsely" in lowered or event_type == "misinformation_viral":
        return [
            f"That claim is false. {spoken}.",
            f"{spoken}. That claim is false.",
        ]
    if "overheated" in lowered or event_type == "safety_incident":
        return [
            "We are sorry for the residents who were evacuated. Their safety comes first. "
            f"{spoken}.",
            "Residents who were evacuated come first, and we are sorry for the disruption. "
            f"{spoken}.",
        ]
    if event_type == "policy_announcement" or "will require" in lowered:
        return [
            spoken,
            f"Here is what the policy does. {spoken}.",
        ]
    return [f"We understand how concerning this is. {spoken}."]


def render_published(messenger: str, hours: float, body: str) -> str:
    hour_value = int(hours)
    unit = "hour" if hour_value == 1 else "hours"
    spoken = body.strip().rstrip(".")
    return f'{hour_value} {unit} after the news broke, {VOICES[messenger]} said: "{spoken}."'


def render_statement(
    strategy: str,
    messenger: str,
    tone: str,
    hours: float | None,
    description: str,
    quote: str | None = None,
) -> str:
    if strategy == "no_comment":
        return "No public statement was issued."
    fact = fact_clause(description)
    if quote:
        body = quote.strip().rstrip(".")
        if fact and fact.lower() not in body.lower():
            body = f"{body}. {fact}"
    else:
        body = BODIES[(strategy, tone)].format(fact=fact)
    hour_value = int(hours)
    unit = "hour" if hour_value == 1 else "hours"
    body = body.strip().rstrip(".")
    return f'{hour_value} {unit} after the news broke, {VOICES[messenger]} said: "{body}."'


def quote_patterns(options: pd.DataFrame) -> list[dict]:
    tagged = options if "strategy" in options.columns else tag_frame(options)
    patterns = []
    seen = set()
    for row in tagged.itertuples(index=False):
        if row.strategy == "no_comment" or row.messenger == "none":
            continue
        quote = normalize_quote(row.response_text)
        if not quote or quote in seen:
            continue
        seen.add(quote)
        patterns.append({"quote": quote, "strategy": row.strategy, "tone": row.tone})
    return patterns


def training_patterns() -> list[dict]:
    return quote_patterns(pd.read_csv(DATA / "event_options_train.csv"))


def iter_actions(
    event_type: str,
    description: str,
    patterns: list[dict] | None = None,
    hours: tuple[int, ...] | None = None,
) -> list[dict]:
    actions, _dropped = _iter_actions(event_type, description, patterns, hours)
    return actions


def _iter_actions(
    event_type: str,
    description: str,
    patterns: list[dict] | None = None,
    hours: tuple[int, ...] | None = None,
) -> tuple[list[dict], list[str]]:
    grid = tuple(hours) if hours is not None else tuple(HOURS)
    allowed = allowed_strategies(event_type, description)
    actions = [
        {
            "strategy": "no_comment",
            "messenger": "none",
            "tone": "none",
            "response_hours": None,
            "text": render_statement("no_comment", "none", "none", None, description),
        }
    ]
    dropped = []
    if "no_comment" not in allowed:
        actions = []
        dropped.append("silence is not allowed")
    # Published candidates are written from the full description. Pasted training quotes
    # are not scored, because those quotes were dropping causes that appear later.
    for body in grounded_bodies(description, event_type):
        strategy, tone = tag_reviewed(body, "official")
        if strategy not in allowed:
            dropped.append(f"{strategy} is not allowed for this event")
            continue
        for messenger in MESSENGERS:
            for hour in grid:
                text = render_published(messenger, hour, body)
                reason = forbidden_reason(text, description, event_type)
                if reason:
                    dropped.append(reason)
                    continue
                actions.append(
                    {
                        "strategy": strategy,
                        "messenger": messenger,
                        "tone": tone,
                        "response_hours": float(hour),
                        "text": text,
                    }
                )
    return actions, dropped


def supplied_candidates(events: pd.DataFrame, options: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add the statements already written for these events, after the same fact check."""
    tagged = options if "strategy" in options.columns else tag_frame(options)
    merged = tagged.merge(events, on="event_id", how="left")
    rows = []
    notes = []
    for row in merged.itertuples(index=False):
        if row.strategy == "no_comment" or row.messenger == "none":
            continue
        reason = forbidden_reason(str(row.response_text), str(row.description), str(row.event_type))
        if reason:
            notes.append(f"{row.event_id}: removed supplied {row.option_id} because {reason}.")
            continue
        if row.strategy not in allowed_strategies(str(row.event_type), str(row.description)):
            notes.append(f"{row.event_id}: removed supplied {row.option_id} because {row.strategy} is not allowed for this event.")
            continue
        rows.append(
            {
                "candidate_id": f"{row.option_id}-supplied",
                "event_id": row.event_id,
                "event_type": row.event_type,
                "severity": row.severity,
                "description": row.description,
                "strategy": row.strategy,
                "messenger": row.messenger,
                "tone": row.tone,
                "response_hours": None if pd.isna(row.response_hours) else float(row.response_hours),
                "text": row.response_text,
            }
        )
    return pd.DataFrame(rows), notes


def action_catalog(events: pd.DataFrame, patterns: list[dict] | None = None) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    notes = []
    for event in events.itertuples(index=False):
        actions, dropped = _iter_actions(event.event_type, event.description, patterns, None)
        counts = Counter(dropped)
        for reason, count in sorted(counts.items()):
            notes.append(f"{event.event_id}: removed {count} candidates because {reason}.")
        for index, action in enumerate(actions):
            rows.append(
                {
                    "candidate_id": f"{event.event_id}-{index:03d}",
                    "event_id": event.event_id,
                    "event_type": event.event_type,
                    "severity": event.severity,
                    "description": event.description,
                    **action,
                }
            )
    return pd.DataFrame(rows), notes


def template_matches_tag(strategy: str, tone: str) -> bool:
    if strategy == "no_comment":
        tagged = tag_reviewed("No public statement was issued.", "none")
        return tagged == ("no_comment", "none")
    body = BODIES[(strategy, tone)].format(fact="The event happened in Riverton")
    return tag_reviewed(body, "official") == (strategy, tone)
