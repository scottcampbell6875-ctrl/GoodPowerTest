"""Local instruction-model baseline.

One offline generation asks a local model to predict segment reactions from the
qualitative profiles and the message or event text. Historical outcomes are not
in the prompt. Later scoring reads the JSON cache and does not load the model.

The profile rubric in llm_baseline.py stays a separate comparison.
"""

from __future__ import annotations

import hashlib
import json
import re

from riverton.paths import ARTIFACTS, DATA, REPORTS, ROOT

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_PATH = ARTIFACTS / "local_llm_cache.json"
SYSTEM_PROMPT = (
    "You predict how one audience segment reacts to a public message. "
    "You have not been shown any historical outcomes, survey results, or other residents' reactions. "
    "Reply with one JSON object and no other text."
)
LIMITS = {
    "support_change": (-3.0, 3.0),
    "trust_change": (-3.0, 3.0),
    "sentiment": (-1.0, 1.0),
    "engaged": (0.0, 1.0),
}
MESSAGE_FIELDS = ("support_change", "sentiment", "engaged")
EVENT_FIELDS = ("trust_change", "sentiment", "support_change")


def profile_text() -> str:
    """The three qualitative segment descriptions, without modeling instructions."""
    raw = (ROOT / "segment_profiles.md").read_text(encoding="utf-8")
    sections = re.findall(r"(## Segment [ABC]:.*?)(?=\n## |\n---|\Z)", raw, flags=re.S)
    if len(sections) != 3:
        raise ValueError("segment_profiles.md does not contain sections A, B, and C")
    return "\n\n".join(section.strip() for section in sections)


def message_prompt(profile: str, row: dict) -> str:
    return (
        f"{profile}\n\n"
        "Predict the average reaction of the named segment. Use only the profile and this message.\n\n"
        f"Segment: {row['segment']}\n"
        f"Messenger: {row['messenger']}\n"
        f"Call to action: {row['cta']}\n"
        f"Word count: {row['word_count']}\n"
        f"Message text:\n{row['text']}\n\n"
        "Return JSON with support_change (number from -3 to 3), "
        "sentiment (number from -1 to 1), and engaged (probability from 0 to 1)."
    )


def event_prompt(profile: str, row: dict) -> str:
    hours = row.get("response_hours")
    hours_text = "blank" if hours is None or str(hours).strip() == "" else str(hours)
    return (
        f"{profile}\n\n"
        "Predict the average reaction of the named segment. Use only the profile and this event response.\n\n"
        f"Segment: {row['segment']}\n"
        f"Event type: {row['event_type']}\n"
        f"Severity: {row['severity']}\n"
        f"What happened:\n{row['description']}\n\n"
        f"Messenger: {row['messenger']}\n"
        f"Hours after the news broke: {hours_text}\n"
        f"Public response:\n{row['response_text']}\n\n"
        "Return JSON with trust_change (number from -3 to 3), "
        "sentiment (number from -1 to 1), and support_change (number from -3 to 3)."
    )


def prompt_jobs() -> list[dict]:
    """One job per training content and segment. Practice files and outcomes are not read."""
    import csv

    profile = profile_text()
    jobs = []
    with (DATA / "messages_train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for segment in ("A", "B", "C"):
                item = {**row, "segment": segment}
                prompt = message_prompt(profile, item)
                jobs.append(_job("message", row["message_id"], segment, prompt, MESSAGE_FIELDS))
    events = {}
    with (DATA / "events_train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            events[row["event_id"]] = row
    with (DATA / "event_options_train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            event = events[row["event_id"]]
            for segment in ("A", "B", "C"):
                item = {**row, **event, "segment": segment}
                prompt = event_prompt(profile, item)
                jobs.append(_job("event", row["option_id"], segment, prompt, EVENT_FIELDS))
    return jobs


def _job(kind: str, content_id: str, segment: str, prompt: str, fields: tuple[str, ...]) -> dict:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return {
        "key": f"{kind}|{content_id}|{segment}|{digest}",
        "kind": kind,
        "id": content_id,
        "segment": segment,
        "prompt": prompt,
        "fields": fields,
    }


def parse_prediction(raw: str, fields: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """Pull one JSON object out of a model reply and keep it on the prompted scale."""
    match = re.search(r"\{.*\}", raw or "", flags=re.S)
    if match is None:
        return None, "no JSON object"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(payload, dict):
        return None, "JSON was not an object"
    parsed = {}
    notes = []
    for field in fields:
        if field not in payload:
            return None, f"missing {field}"
        value = payload[field]
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"{field} was not a number"
        low, high = LIMITS[field]
        if field == "engaged" and 1.0 < number <= 100.0:
            number = number / 100.0
            notes.append("engaged was scaled from a percent")
        if number < low or number > high:
            number = min(high, max(low, number))
            notes.append(f"{field} was clipped to [{low:g}, {high:g}]")
        parsed[field] = number
    return parsed, "; ".join(notes) if notes else None


def load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {"model": MODEL_ID, "items": {}}
    return json.loads(CACHE_PATH.read_text(encoding="utf-8"))


def prediction_frame(kind: str):
    """Rows of cached scores. Imports pandas only when called."""
    import pandas as pd

    cache = load_cache()
    rows = []
    for item in cache.get("items", {}).values():
        if item.get("kind") != kind or not item.get("parsed"):
            continue
        row = {"segment": item["segment"], **item["parsed"]}
        if kind == "message":
            row["message_id"] = item["id"]
        else:
            row["option_id"] = item["id"]
        rows.append(row)
    return pd.DataFrame(rows)


def attach_predictions(frame, kind: str):
    """Repeat each cached content-segment score onto the matching exposure rows."""
    import pandas as pd

    scores = prediction_frame(kind)
    if scores.empty:
        return frame
    id_col = "message_id" if kind == "message" else "option_id"
    renamed = scores.rename(
        columns={
            "support_change": "local_support",
            "sentiment": "local_sentiment",
            "engaged": "local_engaged",
            "trust_change": "local_trust",
        }
    )
    keep = [id_col, "segment"] + [column for column in renamed.columns if column.startswith("local_")]
    merged = frame.merge(renamed[keep], on=[id_col, "segment"], how="left")
    return merged


def cache_is_complete() -> bool:
    cache = load_cache()
    items = cache.get("items", {})
    if cache.get("model") != MODEL_ID:
        return False
    jobs = prompt_jobs()
    return all(job["key"] in items and items[job["key"]].get("parsed") for job in jobs)


def generate(batch_size: int = 4) -> None:
    """Run the local model. Safe to restart: finished keys are skipped."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    jobs = prompt_jobs()
    cache = load_cache()
    if cache.get("model") not in (None, MODEL_ID):
        cache = {"items": {}}
    items = cache.setdefault("items", {})
    pending = [job for job in jobs if not (items.get(job["key"]) or {}).get("parsed")]
    print(f"{len(jobs) - len(pending)} cached, {len(pending)} remaining", flush=True)
    if not pending:
        _write_cache(cache, torch.__version__, None)
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_ID} on {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    revision = str(getattr(model.config, "_commit_hash", "") or "")
    import transformers

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        rendered, replies = _generate_batch(model, tokenizer, [job["prompt"] for job in batch])
        for job, prompt, raw in zip(batch, rendered, replies):
            parsed, note = parse_prediction(raw, job["fields"])
            attempt = {"prompt": prompt, "raw": raw, "parsed": parsed, "note": note}
            if parsed is None:
                retry_prompt = job["prompt"] + "\n\nReply with one JSON object and no other text."
                _, retry_replies = _generate_batch(model, tokenizer, [retry_prompt])
                parsed, note = parse_prediction(retry_replies[0], job["fields"])
                attempt = {
                    "prompt": prompt,
                    "raw": raw,
                    "retry_raw": retry_replies[0],
                    "parsed": parsed,
                    "note": note,
                }
            items[job["key"]] = {
                "kind": job["kind"],
                "id": job["id"],
                "segment": job["segment"],
                "fields": list(job["fields"]),
                **attempt,
            }
        _write_cache(cache, torch.__version__, transformers.__version__, revision)
        done = min(start + batch_size, len(pending))
        print(f"  generated {done}/{len(pending)}", flush=True)
    failed = sum(1 for item in items.values() if not item.get("parsed"))
    print(f"Finished. Unparsed replies: {failed}", flush=True)


def _generate_batch(model, tokenizer, prompts: list[str]) -> tuple[list[str], list[str]]:
    import torch

    rendered = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        rendered.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    encoded = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=1400)
    encoded = encoded.to(model.device)
    input_length = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    replies = [tokenizer.decode(row[input_length:], skip_special_tokens=True) for row in output]
    return rendered, replies


def _write_cache(cache: dict, torch_version: str, transformers_version: str | None, revision: str = "") -> None:
    cache["model"] = MODEL_ID
    cache["revision"] = revision or cache.get("revision", "")
    cache["system_prompt"] = SYSTEM_PROMPT
    cache["torch"] = torch_version
    if transformers_version:
        cache["transformers"] = transformers_version
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def metric_frames(message_frame, event_frame, message_folds, event_folds, message_group, event_group):
    """Decision and row metrics for the cached local model, or None when the cache is incomplete."""
    if not cache_is_complete():
        return None
    import pandas as pd

    from riverton.evaluate import decision_metric_frame, row_metric_frame
    from riverton.train import MESSAGE_OUTCOMES, EVENT_OUTCOMES, _attach_cached

    message_columns = {
        "support_change": "local_support",
        "sentiment": "local_sentiment",
        "engaged": "local_engaged",
    }
    event_columns = {
        "trust_change": "local_trust",
        "sentiment": "local_sentiment",
        "support_change": "local_support",
    }
    messages = attach_predictions(message_frame, "message")
    events = attach_predictions(event_frame, "event")
    message_rows = _attach_cached(
        messages, "message", "message_id", MESSAGE_OUTCOMES, message_folds, message_group, message_columns, "llm"
    )
    event_rows = _attach_cached(
        events, "event", "option_id", EVENT_OUTCOMES, event_folds, event_group, event_columns, "llm"
    )
    parts = [
        decision_metric_frame(message_rows, domain="message"),
        decision_metric_frame(event_rows, domain="event"),
    ]
    for outcome, task in MESSAGE_OUTCOMES:
        y = messages[outcome].to_numpy(dtype=float)
        predicted = messages[message_columns[outcome]].to_numpy(dtype=float)
        parts.append(
            row_metric_frame(
                y, predicted, messages["segment"].to_numpy(), model="llm", domain="message", outcome=outcome, task=task
            )
        )
    for outcome, task in EVENT_OUTCOMES:
        y = events[outcome].to_numpy(dtype=float)
        predicted = events[event_columns[outcome]].to_numpy(dtype=float)
        parts.append(
            row_metric_frame(
                y, predicted, events["segment"].to_numpy(), model="llm", domain="event", outcome=outcome, task=task
            )
        )
    return pd.concat(parts, ignore_index=True, sort=False)


def first_parse_failure() -> dict | None:
    for item in load_cache().get("items", {}).values():
        if item.get("retry_raw") or not item.get("parsed"):
            return item
    return None


def write_report() -> None:
    """Add the cached local model to the metric table without refitting the ensemble."""
    if not cache_is_complete():
        raise SystemExit(f"Local LLM cache is incomplete at {CACHE_PATH}. Generate it before scoring the baseline.")
    import json as json_lib

    import pandas as pd

    from riverton.deck import write_deck
    from riverton.features import event_training_frame, message_training_frame
    from riverton.modeling import prepare_frame
    from riverton.paths import MODEL_PATH
    from riverton.prepare import load_training
    from riverton.train import _llm_miss, _write_model_card, _write_review

    import joblib

    bundle = load_training()
    messages = prepare_frame(
        message_training_frame(bundle["message_exposures"], bundle["respondents"], bundle["messages"]),
        "message",
    )
    events = prepare_frame(
        event_training_frame(bundle["event_exposures"], bundle["respondents"], bundle["events"], bundle["options"]),
        "event",
    )
    checkpoint = joblib.load(ARTIFACTS / "cv_checkpoint.joblib")
    fresh = metric_frames(
        messages,
        events,
        checkpoint["message_folds"],
        checkpoint["event_folds"],
        checkpoint["message_group"],
        checkpoint["event_group"],
    )
    metrics = pd.read_csv(REPORTS / "metrics.csv")
    metrics = metrics[metrics["model"] != "llm"]
    metrics = pd.concat([metrics, fresh], ignore_index=True, sort=False)
    metrics.to_csv(REPORTS / "metrics.csv", index=False)
    ship = json_lib.loads((ARTIFACTS / "ship.json").read_text(encoding="utf-8"))
    _write_model_card(metrics, {**ship["ship"], "bootstrap": ship["bootstrap"]}, ship["reasons"])
    _write_review(bundle["options"])
    _llm_miss(
        pd.read_csv(ARTIFACTS / "oof_message_means.csv"),
        bundle["messages"],
    )
    _append_review()
    write_deck()
    print(f"Added local LLM rows to {REPORTS / 'metrics.csv'}", flush=True)


def prediction_failure_lines() -> list[str]:
    """A held-out miss from the cached replies, compared with the residents who saw the message.

    Cells with fewer than 30 residents are left out. The numbers are the cached
    predictions, not a later correction.
    """
    import numpy as np
    import pandas as pd

    if not CACHE_PATH.exists():
        return []
    exposures = pd.read_csv(DATA / "message_exposures.csv")
    people = pd.read_csv(DATA / "respondents.csv").drop_duplicates("respondent_id")
    messages = pd.read_csv(DATA / "messages_train.csv")
    frame = exposures.merge(people[["respondent_id", "segment"]], on="respondent_id", how="inner")
    observed = pd.to_numeric(frame["support_change"], errors="coerce")
    frame = frame.loc[np.isfinite(observed) & (observed > -90)].copy()
    frame["observed"] = observed.loc[frame.index]
    summary = frame.groupby(["message_id", "segment"], as_index=False).agg(
        observed=("observed", "mean"),
        n=("observed", "size"),
    )
    predicted = prediction_frame("message")
    if predicted.empty:
        return []
    predicted = predicted.rename(columns={"support_change": "predicted"})
    merged = summary.merge(predicted[["message_id", "segment", "predicted"]], on=["message_id", "segment"])
    stable = merged.loc[merged["n"] >= 30].copy()
    if stable.empty:
        return []
    worst = stable.loc[(stable["predicted"] - stable["observed"]).abs().idxmax()]
    text = messages.loc[messages["message_id"] == worst["message_id"], "text"]
    excerpt = str(text.iloc[0])[:220] if len(text) else ""
    lines = [
        "Where a cached prediction missed the residents who saw the message:",
        (
            f"For segment {worst['segment']}, the model predicted support_change {float(worst['predicted']):.0f} "
            f"for `{worst['message_id']}`. The {int(worst['n'])} residents in that segment who saw it had mean support "
            f"{float(worst['observed']):.3f}."
        ),
        f"Message: {excerpt}",
    ]
    ranking = None
    for segment, part in stable.groupby("segment"):
        favorite = part.loc[part["predicted"].idxmax()]
        best = part.loc[part["observed"].idxmax()]
        if favorite["message_id"] == best["message_id"]:
            continue
        if float(favorite["predicted"]) <= float(best["predicted"]):
            continue
        shortfall = float(best["observed"] - favorite["observed"])
        if ranking is None or shortfall > ranking[0]:
            ranking = (shortfall, segment, favorite, best)
    if ranking is not None:
        _shortfall, segment, favorite, best = ranking
        lines.append(
            f"On segment {segment}, the highest cached score was `{favorite['message_id']}` "
            f"at {float(favorite['predicted']):.0f}, with observed mean support {float(favorite['observed']):.3f} "
            f"({int(favorite['n'])} residents). The highest observed support was `{best['message_id']}` "
            f"at {float(best['observed']):.3f} ({int(best['n'])} residents), which the model scored "
            f"{float(best['predicted']):.0f}."
        )
    lines.append("Those cached numbers were kept. The trained model is the one used for picks.")
    return lines


def _append_review() -> None:
    cache = load_cache()
    items = list(cache.get("items", {}).values())
    parsed = [item for item in items if item.get("parsed")]
    failed = [item for item in items if not item.get("parsed")]
    retried = [item for item in items if item.get("retry_raw")]
    lines = [
        "",
        "## Local instruction model",
        "",
        f"Model `{cache.get('model')}`, revision `{cache.get('revision') or 'unknown'}`. "
        f"Torch {cache.get('torch')}, transformers {cache.get('transformers')}.",
        "The prompt contains the three segment descriptions and the message or event text and metadata. "
        "It does not contain exposure rows, outcomes, or respondent history. "
        f"The cache is `{CACHE_PATH.name}` with {len(parsed)} parsed replies"
        + (f" and {len(failed)} unparsed replies." if failed else "."),
        "Scoring reads that cache. It does not load the model, and this baseline is not the shipped scorer.",
        "",
    ]
    example = retried[0] if retried else (failed[0] if failed else None)
    if example is not None:
        raw = example.get("raw") or ""
        lines.append(
            "A reply that failed the JSON parse: "
            + raw.replace("\n", " ")[:400]
        )
        if example.get("parsed"):
            lines.append(
                "The same prompt was sent again with an instruction to return only JSON. "
                f"The corrected parse is {json.dumps(example['parsed'])}."
            )
        else:
            lines.append("A second request still did not return usable JSON, so that item is absent from the metrics.")
    else:
        lines.append("Every reply parsed on the first request. There was no generation error to correct.")
    lines.extend(prediction_failure_lines())
    support_values = sorted({item["parsed"]["support_change"] for item in parsed if item.get("kind") == "message"})
    trust_values = sorted({item["parsed"]["trust_change"] for item in parsed if item.get("kind") == "event"})
    lines.append(
        f"The replies are coarse. Message support_change takes {len(support_values)} values "
        f"({', '.join(f'{value:g}' for value in support_values)}), and event trust_change takes {len(trust_values)} "
        f"({', '.join(f'{value:g}' for value in trust_values)}). Those numbers were kept. They were not replaced with the profile rubric."
    )
    path = REPORTS / "ai_review_log.md"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "\n## Local instruction model"
    if marker in existing:
        existing = existing[: existing.index(marker)]
    path.write_text(existing.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "report":
        write_report()
    else:
        generate()


if __name__ == "__main__":
    main()
