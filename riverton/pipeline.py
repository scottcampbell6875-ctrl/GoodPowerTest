"""Score a practice-format bundle and write the submission files."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from riverton.cluster import assign_unlabeled
from riverton.config import SEGMENTS, TARGETS
from riverton.design import action_catalog, forbidden_reason, supplied_candidates
from riverton.contracts import (
    CLUSTER_COLUMNS,
    EVENT_DESIGN_COLUMNS,
    EVENT_PREDICTION_COLUMNS,
    MESSAGE_PICK_COLUMNS,
    MESSAGE_PREDICTION_COLUMNS,
    validate_clusters,
    validate_event_designs,
    validate_event_predictions,
    validate_message_picks,
    validate_message_predictions,
)
from riverton.compare import _with_flags
from riverton.features import labeled_people
from riverton.modeling import meta_predict, population_means
from riverton.paths import ARTIFACTS, DATA, MODEL_PATH
from riverton.policy import ranking_table, shortlist_ids, smallest_covering_k, tradeoff_lines, wide_scores
from riverton.runs import activate_run, portable_path, report_dir, write_run_frame, write_run_text
from riverton.prepare import load_score_bundle
from riverton.propensity import practice_picks, write_propensity_report
from riverton.quality import clean_respondents
from riverton.tags import tag_frame

BASES = ("ridge", "lgbm", "mlp")


def _propensity(artifact: dict, picks: pd.DataFrame, practice_messages: pd.DataFrame, out_dir: Path) -> None:
    path = ARTIFACTS / "propensity.joblib"
    if not path.exists() or "segment_models" not in artifact:
        print("Propensity model is not in the training artifact; the sensitivity report was not refreshed", flush=True)
        return
    print("Applying the saved propensity model", flush=True)
    saved = joblib.load(path)
    roster = {row.target: row.message_id for row in picks.itertuples(index=False)}
    destination = report_dir(out_dir) / "propensity.md"
    write_propensity_report(
        destination,
        saved["summary"],
        roster,
        practice_picks(saved["ipw_model"], practice_messages),
        practice_picks(artifact["segment_models"]["message"]["segment_ridge"], practice_messages),
    )


def load_artifact(path: Path | None = None) -> dict:
    model_path = path or MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run `python -m riverton.train` first."
        )
    return joblib.load(model_path)


def load_roster() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA / "respondents.csv")
    respondents, _notes = clean_respondents(raw)
    return labeled_people(respondents), respondents


def _blend_contents(slot, family, task, contents, people, domain, id_col) -> pd.DataFrame:
    wide = None
    keys = None
    for name in BASES:
        part = population_means(slot[name], people, contents, domain, task, id_col)
        part = part.rename(columns={"pred": name})
        if wide is None:
            wide = part
            keys = [column for column in part.columns if column != name]
        else:
            wide = wide.merge(part[keys + [name]], on=keys, how="inner")
    matrix = wide[list(BASES)].to_numpy()
    if family == "nn_blend":
        wide["pred"] = matrix @ np.asarray(slot["nn_weights"], dtype=float)
    else:
        wide["pred"] = meta_predict(slot["meta"], matrix, task)
    wide["model"] = family
    return wide


def _score_segment(model, contents: pd.DataFrame, domain: str, id_col: str) -> pd.DataFrame:
    rows = []
    for segment in SEGMENTS:
        chunk = contents.copy()
        chunk["segment"] = segment
        rows.append(chunk)
    frame = _with_flags(pd.concat(rows, ignore_index=True), domain)
    frame["pred"] = np.asarray(model.predict(frame), dtype=float)
    held = frame[[id_col, "segment", "pred"]].copy()
    if "event_id" in frame.columns and id_col != "event_id":
        held["event_id"] = frame["event_id"].to_numpy()
    held["model"] = "segment"
    return held


def _score_hist(constants: dict, contents: pd.DataFrame, id_col: str) -> pd.DataFrame:
    rows = []
    for _, content in contents.iterrows():
        for segment in SEGMENTS:
            row = {id_col: content[id_col], "segment": segment, "pred": float(constants[segment])}
            if "event_id" in contents.columns and id_col != "event_id":
                row["event_id"] = content["event_id"]
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["model"] = "hist_mean"
    return frame


def score_contents(artifact: dict, domain: str, outcome: str, contents: pd.DataFrame, people: pd.DataFrame, id_col: str) -> pd.DataFrame:
    family = artifact["ship"][domain]
    if family in {"segment_ridge", "segment_ridge_weighted"}:
        means = _score_segment(artifact["segment_models"][domain][family], contents, domain, id_col)
        means["model"] = family
        return means
    if family == "hist_mean":
        return _score_hist(artifact["hist_mean"][domain], contents, id_col)
    slot = artifact[domain][outcome]
    task = slot["task"]
    if family in {"stack", "nn_blend"}:
        return _blend_contents(slot, family, task, contents, people, domain, id_col)
    means = population_means(slot[family], people, contents, domain, task, id_col)
    means["model"] = family
    return means


def _segment_order(frame: pd.DataFrame, id_col: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["segment"] = pd.Categorical(frame["segment"], categories=list(SEGMENTS), ordered=True)
    return frame.sort_values([id_col, "segment"]).reset_index(drop=True)


def _write(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, na_rep="")


def _segment_rank(wide: pd.DataFrame, target: str, item) -> int | None:
    if item not in wide.index:
        return None
    order = list(wide[target].sort_values(ascending=False).index)
    return order.index(item) + 1


def _rerank_cache(out_dir: Path) -> dict | None:
    """Reuse a shortlist only from this run's own report directory."""
    local = report_dir(out_dir) / "rerank_benchmark.json"
    if not local.exists():
        return None
    return json.loads(local.read_text(encoding="utf-8"))


def _write_rerank_report(payload: dict, out_dir: Path) -> None:
    lines = [
        "# Two-stage design scoring",
        "",
        "Every candidate is ranked by the segment-level text model. The resident ensemble then scores the shortlist. "
        "The check below is whether that shortlist still contains the candidate the full ensemble would have picked. "
        "A miss keeps the full search.",
        "",
    ]
    if payload.get("matched"):
        lines.append(
            f"The shortlist of {payload['k']} candidates per target contained the full-ensemble winner for every event and every target."
        )
    else:
        lines.append(
            "The shortlist did not contain every full-ensemble winner. Live scoring evaluates the full candidate list."
        )
    lines.append("")
    for event_id, targets in payload.get("events", {}).items():
        bits = ", ".join(
            f"{target} rank {targets[target]['segment_rank']}" for target in TARGETS if target in targets
        )
        lines.append(f"- {event_id}: segment-model rank of the ensemble winner, {bits}.")
    write_run_text(out_dir, "rerank_benchmark.md", "\n".join(lines) + "\n")
    raw = json.dumps(payload, indent=2) + "\n"
    (report_dir(out_dir) / "rerank_benchmark.json").write_text(raw, encoding="utf-8")


def _design_responses(artifact, bundle, options, option_contents, option_wide, people, out_dir: Path) -> tuple[list[dict], list[str]]:
    catalog, dropped = action_catalog(bundle["events"])
    supplied, supplied_notes = supplied_candidates(bundle["events"], options)
    if not supplied.empty:
        catalog = pd.concat([catalog, supplied], ignore_index=True)
    dropped.extend(supplied_notes)
    saved = _rerank_cache(out_dir)
    fingerprint = artifact.get("fingerprint")
    reuse = bool(
        saved and saved.get("matched") and saved.get("k") and saved.get("fingerprint") == fingerprint
    )
    segment_model = artifact.get("segment_models", {}).get("event", {}).get("segment_ridge")
    design_rows = []
    notes = [
        "# Event design notes",
        "",
        "Each exported sentence is the sentence the trained model scored. A statement is not edited after that score.",
        "",
    ]
    coverage = {}
    for event in bundle["events"].itertuples(index=False):
        print(f"  {event.event_id}", flush=True)
        subset = catalog[catalog["event_id"] == event.event_id].reset_index(drop=True)
        if subset.empty:
            notes.append(f"- {event.event_id}: no eligible statement remained after the fact check.")
            continue
        contents = subset[
            [
                "candidate_id",
                "event_id",
                "text",
                "description",
                "messenger",
                "strategy",
                "tone",
                "response_hours",
                "event_type",
                "severity",
            ]
        ].rename(columns={"candidate_id": "option_id"})
        contents["response_text"] = contents["text"]
        segment_wide = None
        if segment_model is not None and len(contents):
            segment_means = _score_segment(segment_model, contents, "event", "option_id")
            segment_wide = wide_scores(segment_means, "option_id", "pred")
        if reuse and segment_wide is not None:
            keep = shortlist_ids(segment_wide, int(saved["k"]))
            chosen = contents[contents["option_id"].isin(keep)].reset_index(drop=True)
            if chosen.empty:
                chosen = contents
            print(f"    shortlist {len(chosen)} of {len(contents)}", flush=True)
        else:
            chosen = contents
        means = score_contents(artifact, "event", "trust_change", chosen, people, "option_id")
        means = means.rename(columns={"option_id": "candidate_id"})
        scored = wide_scores(means, "candidate_id", "pred")
        event_options = option_contents.loc[option_contents["event_id"] == event.event_id, "option_id"]
        option_block = option_wide.loc[option_wide.index.isin(event_options)]
        winners = []
        coverage[event.event_id] = {}
        for target in TARGETS:
            winner_id = scored[target].idxmax()
            winners.append(winner_id)
            action = subset.loc[subset["candidate_id"] == winner_id].iloc[0]
            best_option = option_block[target].idxmax() if len(option_block) else None
            best_option_score = float(option_block.loc[best_option, target]) if best_option is not None else np.nan
            design_score = float(scored.loc[winner_id, target])
            design_rows.append(
                {
                    "event_id": event.event_id,
                    "target": target,
                    "strategy": action["strategy"],
                    "messenger": action["messenger"],
                    "tone": action["tone"],
                    "response_hours": action["response_hours"],
                    "response_text": action["text"],
                }
            )
            gap = design_score - best_option_score
            if best_option is None:
                note = (
                    f"- {event.event_id} / {target}: {action['strategy']}, {action['messenger']}, "
                    f"{action['tone']}, hours={action['response_hours']}. "
                    f"Predicted trust {design_score:.3f}. No prepared statement was supplied."
                )
            else:
                note = (
                    f"- {event.event_id} / {target}: {action['strategy']}, {action['messenger']}, "
                    f"{action['tone']}, hours={action['response_hours']}. "
                    f"Predicted trust {design_score:.3f} versus highest supplied option {best_option} at {best_option_score:.3f} "
                    f"(predicted difference {gap:.3f}). This is not regret: the new statement has no observed outcome."
                )
            if gap < -1e-9 and best_option is not None:
                option_row = option_contents.loc[option_contents["option_id"] == best_option]
                reason = None
                if len(option_row):
                    reason = forbidden_reason(
                        str(option_row.iloc[0]["response_text"]),
                        str(option_row.iloc[0]["description"]),
                        str(option_row.iloc[0]["event_type"]),
                    )
                if reason:
                    note += f" {best_option} scores higher and was not eligible: {reason}."
                else:
                    note += f" {best_option} is eligible and its supplied score is higher than the selected design."
            notes.append(note)
            segment_bits = ", ".join(
                f"{segment} {float(means.loc[(means['candidate_id'] == winner_id) & (means['segment'] == segment), 'pred'].iloc[0]):.3f}"
                for segment in SEGMENTS
            )
            notes.append(f"  Segment scores: {segment_bits}.")
            if segment_wide is not None:
                coverage[event.event_id][target] = {
                    "winner": str(winner_id),
                    "segment_rank": _segment_rank(segment_wide, target, winner_id),
                }
        if segment_wide is not None and not reuse:
            coverage[event.event_id]["covering_k"] = smallest_covering_k(segment_wide, winners)
    if not reuse and coverage:
        covering = [item.get("covering_k") for item in coverage.values()]
        matched = all(item is not None for item in covering)
        payload = {
            "fingerprint": fingerprint,
            "matched": matched,
            "k": max(covering) if matched else None,
            "events": {
                event_id: {target: values[target] for target in TARGETS if target in values}
                for event_id, values in coverage.items()
            },
        }
        _write_rerank_report(payload, out_dir)
        if matched:
            notes.extend(
                [
                    "",
                    f"The segment-level shortlist of {payload['k']} candidates per target contained the ensemble winner on every event. Later scoring commands use that shortlist.",
                    "",
                ]
            )
        else:
            notes.extend(
                [
                    "",
                    "The segment-level shortlist missed at least one ensemble winner, so this run scored every candidate.",
                    "",
                ]
            )
    if dropped:
        notes.extend(["", "## Candidates removed before scoring", ""])
        notes.extend(f"- {line}" for line in dropped)
    return design_rows, notes


def score_bundle(
    messages_path: Path,
    events_path: Path,
    options_path: Path,
    out_dir: Path,
    publish: bool = True,
) -> dict[str, pd.DataFrame]:
    artifact = load_artifact()
    bundle = load_score_bundle(messages_path, events_path, options_path)
    people, respondents = load_roster()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Scoring with message model {artifact['ship']['message']} and event model {artifact['ship']['event']}", flush=True)

    message_contents = bundle["messages"][["message_id", "text", "messenger", "cta", "word_count"]].copy()
    message_means = score_contents(artifact, "message", "support_change", message_contents, people, "message_id")
    predictions = message_means.rename(columns={"pred": "pred_support_change"})[
        ["message_id", "segment", "pred_support_change"]
    ]
    predictions = _segment_order(predictions, "message_id")
    wide = wide_scores(predictions, "message_id", "pred_support_change")
    picks = pd.DataFrame(
        [{"target": target, "message_id": wide[target].idxmax()} for target in TARGETS]
    )
    lines = tradeoff_lines(wide, artifact.get("message_error_sd"), artifact.get("message_residuals"))
    print("\n".join(lines), flush=True)
    write_run_text(out_dir, "tradeoffs.md", "\n".join(lines) + "\n")
    rankings = ranking_table(wide, "message_id")
    text_lookup = bundle["messages"][["message_id", "text", "messenger", "cta"]]
    rankings = rankings.merge(text_lookup, on="message_id", how="left")
    write_run_frame(out_dir, "message_rankings.csv", rankings)

    print("Scoring provided event options", flush=True)
    option_columns = [
        "option_id",
        "event_id",
        "text",
        "description",
        "response_text",
        "messenger",
        "strategy",
        "tone",
        "response_hours",
        "event_type",
        "severity",
    ]
    if bundle["options"].empty:
        options = bundle["options"]
        option_contents = pd.DataFrame(columns=option_columns)
        option_predictions = pd.DataFrame(columns=["option_id", "segment", "pred_trust_change"])
        option_wide = pd.DataFrame(columns=list(SEGMENTS) + list(TARGETS))
        option_rankings = pd.DataFrame(columns=["option_id", "audience", "score", "rank", "event_id", "text", "messenger", "strategy", "tone", "response_hours"])
    else:
        options = tag_frame(bundle["options"])
        option_contents = options.merge(bundle["events"], on="event_id", how="left")
        option_contents["text"] = option_contents["response_text"]
        option_contents = option_contents[option_columns]
        option_means = score_contents(artifact, "event", "trust_change", option_contents, people, "option_id")
        option_predictions = option_means.rename(columns={"pred": "pred_trust_change"})[
            ["option_id", "segment", "pred_trust_change"]
        ]
        option_predictions = _segment_order(option_predictions, "option_id")
        option_wide = wide_scores(option_predictions, "option_id", "pred_trust_change")
        option_rankings = ranking_table(option_wide, "option_id")
        option_rankings = option_rankings.merge(
            option_contents[["option_id", "event_id", "text", "messenger", "strategy", "tone", "response_hours"]],
            on="option_id",
            how="left",
        )
    write_run_frame(out_dir, "event_option_rankings.csv", option_rankings)

    print("Designing responses", flush=True)
    design_rows, notes = _design_responses(artifact, bundle, options, option_contents, option_wide, people, out_dir)
    if design_rows:
        designs = pd.DataFrame(design_rows)
        target_order = {name: index for index, name in enumerate(TARGETS)}
        designs["_order"] = designs["target"].map(target_order)
        designs = designs.sort_values(["event_id", "_order"]).drop(columns="_order")
    else:
        designs = pd.DataFrame(columns=EVENT_DESIGN_COLUMNS)
    write_run_text(out_dir, "design_notes.md", "\n".join(notes) + "\n")

    cluster_path = ARTIFACTS / "cluster_assignments.csv"
    if cluster_path.exists():
        print("Loading saved cluster assignments", flush=True)
        clusters = pd.read_csv(cluster_path)
    else:
        print("Assigning unlabeled residents", flush=True)
        clusters, _metrics = assign_unlabeled(respondents)
        clusters.to_csv(cluster_path, index=False)

    validate_message_predictions(predictions)
    validate_message_picks(picks)
    validate_event_predictions(option_predictions)
    validate_event_designs(designs)
    validate_clusters(clusters)

    _write(predictions[MESSAGE_PREDICTION_COLUMNS], out_dir / "message_predictions.csv")
    _write(picks[MESSAGE_PICK_COLUMNS], out_dir / "message_picks.csv")
    _write(option_predictions[EVENT_PREDICTION_COLUMNS], out_dir / "event_option_predictions.csv")
    _write(designs[EVENT_DESIGN_COLUMNS], out_dir / "event_designs.csv")
    _write(clusters[CLUSTER_COLUMNS], out_dir / "cluster_assignments.csv")
    manifest = {
        "messages": portable_path(messages_path),
        "events": portable_path(events_path),
        "options": portable_path(options_path),
        "out": portable_path(out_dir),
        "ship": artifact["ship"],
        "ensemble": artifact.get("ensemble"),
        "fingerprint": artifact.get("fingerprint"),
    }
    _propensity(artifact, picks, bundle["messages"], out_dir)
    write_run_text(out_dir, "run_manifest.json", json.dumps(manifest, indent=2) + "\n")
    if publish:
        activate_run(out_dir)
    return {
        "predictions": predictions,
        "picks": picks,
        "option_predictions": option_predictions,
        "designs": designs,
        "clusters": clusters,
        "lines": lines,
    }
