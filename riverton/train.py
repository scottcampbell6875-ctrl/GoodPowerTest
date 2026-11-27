"""Train the comparison set and write the metric report.

Validation holds out whole messages or whole events. Segment scores used for
regret are means over the labeled roster, which is the broadcast population.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from riverton.compare import (
    _with_flags,
    content_table,
    fit_segment_pipeline,
    group_folds_from_frame,
    hist_oof,
    oof_by_group,
    template_holdout,
)
from riverton.cluster import assign_unlabeled
from riverton.config import ENSEMBLE_PROTOCOL, EVENT_SHIP_OUTCOME, FEATURE_VERSION, MESSAGE_SHIP_OUTCOME, SEED
from riverton.ensemble import FAMILIES as BASE_FAMILIES, inner_oof_matrix
from riverton.fingerprint import package_fingerprint
from riverton.evaluate import bootstrap_regret, choose_ship, decision_metric_frame, row_metric_frame
from riverton.features import event_training_frame, labeled_people, message_training_frame
from riverton.llm_baseline import attach_event_baseline, attach_message_baseline, write_cache
from riverton.local_llm import cache_is_complete, metric_frames
from riverton.modeling import (
    content_folds,
    fit_meta,
    make_estimator,
    meta_predict,
    nonnegative_weights,
    population_means,
    predict_values,
    prepare_frame,
)
from riverton.selection import select_text_params
from riverton.paths import ARTIFACTS, MODEL_PATH, REPORTS
from riverton.prepare import load_training
from riverton.propensity import exposure_frame, propensity_summary, weighted_content_table
from riverton.tags import disagreement_rows

np.random.seed(SEED)

MESSAGE_OUTCOMES = (
    ("support_change", "reg"),
    ("sentiment", "reg"),
    ("engaged", "clf"),
)
EVENT_OUTCOMES = (
    ("trust_change", "reg"),
    ("sentiment", "reg"),
    ("support_change", "reg"),
)
FAMILIES = BASE_FAMILIES
LLM_COLUMNS = {
    ("message", "support_change"): "llm_support",
    ("message", "sentiment"): "llm_sentiment",
    ("message", "engaged"): "llm_engaged",
    ("event", "trust_change"): "llm_trust",
    ("event", "sentiment"): "llm_sentiment",
    ("event", "support_change"): "llm_support",
}


def _true_means(frame: pd.DataFrame, id_col: str, outcome: str) -> pd.DataFrame:
    usable = frame.loc[np.isfinite(frame[outcome].to_numpy())]
    keys = [id_col, "segment"] + (["event_id"] if id_col != "event_id" and "event_id" in usable.columns else [])
    grouped = usable.groupby(keys, as_index=False)[outcome].mean().rename(columns={outcome: "y"})
    return grouped


def _cv_bases(frame, people, domain, outcomes, id_col, content_columns, content_lookup):
    group_col = "message_id" if domain == "message" else "event_id"
    groups = frame[group_col].to_numpy()
    folds = content_folds(groups)
    oof = {
        outcome: {family: np.full(len(frame), np.nan) for family in FAMILIES}
        for outcome, _ in outcomes
    }
    population_parts = []
    params_by_fold = []
    labels = content_lookup[group_col].astype(str)
    for fold, (train_index, test_index) in enumerate(folds):
        train_groups = set(frame.iloc[train_index][group_col].astype(str))
        params = select_text_params(
            content_lookup.loc[labels.isin(train_groups)],
            group_col,
            id_col,
        )
        params_by_fold.append(params)
        print(
            f"  {domain} fold {fold + 1}/{len(folds)} "
            f"text={params['max_features']} alpha={params['ridge_alpha']} svd={params['svd_components']}",
            flush=True,
        )
        contents = (
            frame.iloc[test_index][content_columns]
            .drop_duplicates(id_col if domain == "message" else "option_id")
            .reset_index(drop=True)
        )
        for outcome, task in outcomes:
            y = frame[outcome].to_numpy(dtype=float)
            train_fit = train_index[np.isfinite(y[train_index])]
            test_eval = test_index[np.isfinite(y[test_index])]
            for family in FAMILIES:
                model = make_estimator(domain, family, task, **params)
                model.fit(frame.iloc[train_fit], y[train_fit])
                oof[outcome][family][test_eval] = predict_values(model, frame.iloc[test_eval], task)
                means = population_means(model, people, contents, domain, task, id_col)
                means["fold"] = fold
                means["outcome"] = outcome
                means["model"] = family
                population_parts.append(means)
    return oof, pd.concat(population_parts, ignore_index=True), folds, group_col, params_by_fold


def _without_ensembles(population: pd.DataFrame) -> pd.DataFrame:
    return population.loc[~population["model"].isin(["stack", "nn_blend"])].reset_index(drop=True)


def _stack_pass(frame, oof, population, folds, outcomes, id_col, group_col, domain, params_by_fold):
    """Fit ensemble weights on inner out-of-fold predictions of the outer training groups."""
    inner_by_fold = []
    for fold, (train_index, _test_index) in enumerate(folds):
        print(f"  nested {domain} ensemble, outer fold {fold + 1}/{len(folds)}", flush=True)
        inner_by_fold.append(
            inner_oof_matrix(frame, train_index, group_col, domain, params_by_fold[fold], outcomes)
        )
    stack_population = []
    for outcome, task in outcomes:
        y = frame[outcome].to_numpy(dtype=float)
        outer = np.column_stack([oof[outcome][family] for family in FAMILIES])
        stacked = np.full(len(frame), np.nan)
        blended = np.full(len(frame), np.nan)
        base = population[population["outcome"] == outcome]
        for fold, (_train_index, test_index) in enumerate(folds):
            inner = inner_by_fold[fold][outcome]
            usable_inner = np.isfinite(y) & np.isfinite(inner).all(axis=1)
            meta = fit_meta(task)
            target = y[usable_inner] if task == "reg" else y[usable_inner].astype(int)
            meta.fit(inner[usable_inner], target)
            weights = nonnegative_weights(inner[usable_inner], y[usable_inner])
            usable_outer = np.isfinite(y) & np.isfinite(outer).all(axis=1)
            test_eval = test_index[usable_outer[test_index]]
            stacked[test_eval] = meta_predict(meta, outer[test_eval], task)
            blended[test_eval] = outer[test_eval] @ weights
            if task != "reg":
                continue
            fold_rows = base[base["fold"] == fold]
            index_cols = [id_col, "segment"] + (["event_id"] if "event_id" in fold_rows.columns else [])
            wide = fold_rows.pivot_table(index=index_cols, columns="model", values="pred", aggfunc="first")
            wide = wide.dropna(subset=list(FAMILIES)).reset_index()
            if wide.empty:
                continue
            base_matrix = wide[list(FAMILIES)].to_numpy()
            for name, predicted in (
                ("stack", meta.predict(base_matrix) if task == "reg" else meta_predict(meta, base_matrix, task)),
                ("nn_blend", base_matrix @ weights),
            ):
                held = wide[index_cols].copy()
                held["pred"] = predicted
                held["fold"] = fold
                held["outcome"] = outcome
                held["model"] = name
                stack_population.append(held)
        oof[outcome]["stack"] = stacked
        oof[outcome]["nn_blend"] = blended
    extra = pd.concat(stack_population, ignore_index=True) if stack_population else pd.DataFrame()
    return extra


def _decision_table(frame, population, id_col, outcomes) -> pd.DataFrame:
    pieces = []
    for outcome, _task in outcomes:
        truth = _true_means(frame, id_col, outcome)
        part = population[population["outcome"] == outcome].merge(truth, on=[column for column in truth.columns if column != "y"], how="inner")
        pieces.append(part)
    table = pd.concat(pieces, ignore_index=True)
    table = table.rename(columns={"pred": "p"})
    if "decision_id" not in table.columns:
        table["decision_id"] = table[id_col]
    return table


def _attach_cached(frame, domain, id_col, outcomes, folds, group_col, columns, model_name) -> pd.DataFrame:
    """Score a cached content-segment baseline on the same held-out folds as the trained models."""
    content_fold = {}
    for fold, (_train, test_index) in enumerate(folds):
        for content_id in frame.iloc[test_index][group_col].astype(str).unique():
            content_fold[content_id] = fold
    rows = []
    for outcome, _task in outcomes:
        column = columns[outcome]
        keys = [id_col, "segment"] + (["event_id"] if domain == "event" else [])
        grouped = frame.groupby(keys, as_index=False)[column].mean().rename(columns={column: "p"})
        truth = _true_means(frame, id_col, outcome)
        merged = grouped.merge(truth, on=[c for c in truth.columns if c != "y"], how="inner")
        merged["fold"] = merged[group_col].astype(str).map(content_fold)
        merged["outcome"] = outcome
        merged["model"] = model_name
        merged["decision_id"] = merged[id_col]
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def _attach_llm(frame, population, domain, id_col, outcomes, folds, group_col) -> tuple[pd.DataFrame, dict]:
    columns = {outcome: LLM_COLUMNS[(domain, outcome)] for outcome, _task in outcomes}
    return _attach_cached(frame, domain, id_col, outcomes, folds, group_col, columns, "profile"), {}


def _refit(frame, domain, outcomes, params: dict, group_col: str):
    """Deployed ensemble weights come from an inner grouped split of all training groups."""
    print(f"  production ensemble weights for {domain}", flush=True)
    inner = inner_oof_matrix(frame, np.arange(len(frame)), group_col, domain, params, outcomes)
    stored = {}
    for outcome, task in outcomes:
        y = frame[outcome].to_numpy(dtype=float)
        mask = np.isfinite(y)
        slot = {"task": task, "text_params": params}
        for family in FAMILIES:
            model = make_estimator(domain, family, task, **params)
            model.fit(frame.loc[mask], y[mask] if task == "reg" else y[mask].astype(int))
            slot[family] = model
        matrix = inner[outcome]
        meta_mask = mask & np.isfinite(matrix).all(axis=1)
        meta = fit_meta(task)
        target = y[meta_mask] if task == "reg" else y[meta_mask].astype(int)
        meta.fit(matrix[meta_mask], target)
        slot["meta"] = meta
        slot["nn_weights"] = nonnegative_weights(matrix[meta_mask], y[meta_mask])
        stored[outcome] = slot
    return stored


def _drivers(table: pd.DataFrame, attributes: pd.DataFrame, id_col: str, columns: list[str]) -> pd.DataFrame:
    merged = table.merge(attributes[[id_col, *columns]].drop_duplicates(id_col), on=id_col, how="left")
    pieces = []
    for column in columns:
        grouped = (
            merged.groupby(["segment", column], as_index=False)
            .agg(n=("y", "size"), mean_true=("y", "mean"), mean_pred=("p", "mean"))
        )
        grouped["feature"] = column
        grouped = grouped.rename(columns={column: "level"})
        pieces.append(grouped)
    return pd.concat(pieces, ignore_index=True)


def _write_drivers(message_table, event_table, messages, options, ship: dict) -> None:
    message_view = message_table[
        (message_table["model"] == ship["message"]) & (message_table["outcome"] == MESSAGE_SHIP_OUTCOME)
    ]
    event_view = event_table[
        (event_table["model"] == ship["event"]) & (event_table["outcome"] == EVENT_SHIP_OUTCOME)
    ]
    message_drivers = _drivers(message_view, messages, "message_id", ["messenger", "cta"])
    option_attrs = options.rename(columns={"option_id": "option_id"})
    event_drivers = _drivers(event_view, option_attrs, "option_id", ["messenger", "strategy", "tone"])
    message_drivers.to_csv(REPORTS / "message_drivers.csv", index=False)
    event_drivers.to_csv(REPORTS / "event_drivers.csv", index=False)
    lines = ["# What drives each segment", "", "Figures are out-of-fold population predictions from the shipped model, beside the observed exposed mean.", ""]
    for segment in ("A", "B", "C"):
        lines.append(f"## Segment {segment}")
        part = message_drivers[(message_drivers["segment"] == segment) & (message_drivers["feature"] == "messenger")]
        part = part.sort_values("mean_pred", ascending=False)
        lines.append("Message messengers, predicted support then observed support:")
        for _, row in part.iterrows():
            lines.append(
                f"- {row['level']}: predicted {row['mean_pred']:.3f}, observed {row['mean_true']:.3f} (n={int(row['n'])})"
            )
        residual = message_view.loc[message_view["segment"] == segment, "y"] - message_view.loc[message_view["segment"] == segment, "p"]
        lines.append(f"Confidence: standard deviation of message-level error is {float(residual.std()):.3f}.")
        trust = event_view.loc[event_view["segment"] == segment]
        if len(trust):
            trust_error = trust["y"] - trust["p"]
            lines.append(f"Event-level trust error standard deviation is {float(trust_error.std()):.3f}.")
        lines.append("")
    (REPORTS / "drivers.md").write_text("\n".join(lines), encoding="utf-8")


def _write_review(options: pd.DataFrame) -> None:
    tagged = options if "naive_strategy" in options.columns else options
    disagreed = disagreement_rows(tagged)
    example = disagreed.iloc[0] if len(disagreed) else None
    example_text = ""
    if example is not None:
        example_text = (
            f"Example the review changed: \"{example['response_text']}\". "
            f"The first-pass tagger called it `{example['naive_strategy']}` because a denial phrase is present. "
            f"The reviewed label is `{example['strategy']}` / `{example['tone']}`, because the operative offer is a credit."
        )
    text = f"""# AI review log

Predictions in the submission files come from the trained models. Nothing in this package calls a hosted language model.

1. Two baselines that do not see outcomes. The profile rubric in `riverton/llm_baseline.py` is a hand rule and is labeled `profile`. The local instruction model is labeled `llm`. It is asked once, from the segment descriptions plus the message or event text, and the replies are cached. Neither baseline is the shipped scorer. No file is sent to Claude or GPT.
2. Response tags. A first-pass tagger and a reviewed tagger both run on every historical response. They disagree on {len(disagreed)} of {len(tagged)} responses. {example_text}
3. Designed statements. The search scores a finished sentence built from the whole event description. The file contains that scored sentence. Nothing is rewritten after the score. A statement is removed when it omits a documented cause, leaves a false claim uncorrected, skips the people affected, announces a meeting the description does not, or adds a payment, place, reopening, or corrective-action count the description does not support.

The miss a person caught is the tagger, not a hosted-model draft. The unreviewed tagger treats "Although we are not at fault, we will offer a one-time credit" as deflect. The reviewed label is compensate, because the operative offer is a credit. That correction is what the model trains on.
"""
    (REPORTS / "ai_review_log.md").write_text(text, encoding="utf-8")


def _write_model_card(metrics: pd.DataFrame, ship: dict, reasons: dict) -> None:
    lines = [
        "# Model card",
        "",
        f"Message scores ship with `{ship['message']}`. {reasons['message']}",
        "",
        f"Event scores ship with `{ship['event']}`. {reasons['event']}",
        "",
        "The shipped score for a segment is the mean prediction across every labeled resident in that segment. Regret is how much worse the picked item is than the true best item on held-out content (0 is a perfect pick).",
        "",
        "Early stopping inside the neural net uses a random slice of the training fold only. The test messages and events stay out of that slice.",
        "",
        "Stacking is linear, and the reported ensemble numbers use a nested split. For each outer test fold, the stacking weights are fit on an inner grouped cross-validation of the outer training groups only. The outer test content is not in those base-model fits and is not in the weight fit. The weights are then applied to base predictions from models trained on the whole outer training slice. Because the meta-model is linear, the mean of stacked person-level predictions equals the meta-model applied to the mean base predictions. The nonnegative blend uses weights that sum to one and are fit on the same inner predictions. The deployed weights are fit the same way on all training groups, and the base models used for scoring are then refit on all training rows. Text width, the ridge penalty, and the SVD size are chosen on grouped folds of each outer training slice. A blend ships only when its regret is strictly lower than every single model, including the segment-level ridge and the historical segment mean. The profile rubric and the local instruction-model baseline are comparisons. They are not eligible to ship.",
        "",
    ]
    if "bootstrap" in ship:
        for domain, payload in ship["bootstrap"].items():
            lines.append(
                f"{domain} shipped-model regret bootstrap (content groups, 200 draws): "
                f"mean {payload['mean']:.3f}, 95% interval {payload['low']:.3f} to {payload['high']:.3f}."
            )
        lines.append("")
    show = metrics[(metrics["level"] == "decision") & (metrics["outcome"].isin([MESSAGE_SHIP_OUTCOME, EVENT_SHIP_OUTCOME]))]
    lines.append(show.sort_values(["domain", "outcome", "model", "segment"]).to_csv(index=False))
    (REPORTS / "model_card.md").write_text("\n".join(lines), encoding="utf-8")


def _llm_miss(message_table: pd.DataFrame, messages: pd.DataFrame) -> None:
    view = message_table[
        (message_table["outcome"] == MESSAGE_SHIP_OUTCOME) & (message_table["model"] == "profile")
    ]
    chosen = None
    for segment, subset in view.groupby("segment"):
        subset = subset.drop_duplicates("decision_id")
        if subset.empty:
            continue
        favorite = subset.loc[subset["p"].idxmax()]
        observed_best = subset.loc[subset["y"].idxmax()]
        shortfall = float(observed_best["y"] - favorite["y"])
        if chosen is None or shortfall > chosen[0]:
            chosen = (shortfall, segment, favorite, observed_best)
    if chosen is None:
        return
    _shortfall, segment, favorite, observed_best = chosen
    def _excerpt(message_id: str) -> str:
        text = messages.loc[messages["message_id"] == message_id, "text"]
        return str(text.iloc[0])[:220] if len(text) else ""
    addition = (
        "\n\n## Where the profile rubric missed\n\n"
        f"On held-out content, the rubric's highest score for segment {segment} was message "
        f"`{favorite['decision_id']}` at {float(favorite['p']):.3f}. Residents who saw it had mean support "
        f"{float(favorite['y']):.3f}. The highest observed support in that segment was "
        f"`{observed_best['decision_id']}` at {float(observed_best['y']):.3f}, which the rubric scored "
        f"{float(observed_best['p']):.3f}.\n"
        f"Rubric pick: {_excerpt(str(favorite['decision_id']))}\n"
        f"Observed best: {_excerpt(str(observed_best['decision_id']))}\n"
        "The rubric does not see outcomes, so it cannot learn which wording actually moved the segment. "
        "The trained model is the one used for picks.\n"
    )
    path = REPORTS / "ai_review_log.md"
    path.write_text(path.read_text(encoding="utf-8") + addition, encoding="utf-8")


def _hist_constants(frame: pd.DataFrame, outcome: str) -> dict:
    usable = frame.loc[np.isfinite(frame[outcome].to_numpy(dtype=float))]
    return {str(segment): float(part[outcome].mean()) for segment, part in usable.groupby("segment")}


def _benchmarks(lookup, folds, params_by_fold, refit_params, domain, outcome, id_col, group_col):
    shared = dict(domain=domain, id_col=id_col, group_col=group_col, params_by_fold=params_by_fold)
    pieces = [
        oof_by_group(lookup, folds, mode="text", model_name="segment_ridge", weighted=False, **shared),
        oof_by_group(lookup, folds, mode="text", model_name="segment_ridge_weighted", weighted=True, **shared),
        hist_oof(lookup, folds, id_col, group_col),
        oof_by_group(lookup, folds, mode="metadata", model_name="ablation_metadata", weighted=False, **shared),
        oof_by_group(lookup, folds, mode="flags", model_name="ablation_flags", weighted=False, **shared),
    ]
    if not pieces[0].empty:
        text_view = pieces[0].copy()
        text_view["model"] = "ablation_text"
        pieces.append(text_view)
    holdout = template_holdout(lookup, domain, refit_params, id_col)
    pieces.append(holdout)
    kept = []
    for part in pieces:
        if part is None or part.empty:
            continue
        part = part.copy()
        part["outcome"] = outcome
        kept.append(part)
    combined = pd.concat(kept, ignore_index=True)
    official = {"segment_ridge", "segment_ridge_weighted", "hist_mean"}
    return combined[combined["model"].isin(official)].copy(), combined[~combined["model"].isin(official)].copy()


def train() -> dict:
    print("Loading and cleaning", flush=True)
    bundle = load_training()
    _write_review(bundle["options"])
    people = labeled_people(bundle["respondents"])
    print("Building message frame", flush=True)
    messages = prepare_frame(
        message_training_frame(bundle["message_exposures"], bundle["respondents"], bundle["messages"]),
        "message",
    )
    messages = attach_message_baseline(messages)
    print("Building event frame", flush=True)
    events = prepare_frame(
        event_training_frame(
            bundle["event_exposures"], bundle["respondents"], bundle["events"], bundle["options"]
        ),
        "event",
    )
    events = attach_event_baseline(events)
    write_cache(messages, events)

    message_contents = ["message_id", "text", "messenger", "cta", "word_count"]
    event_contents = [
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
    print("Building content-segment tables", flush=True)
    message_lookup = content_table(messages, "message", MESSAGE_SHIP_OUTCOME)
    event_lookup = content_table(events, "event", EVENT_SHIP_OUTCOME)
    fingerprint = package_fingerprint()
    checkpoint_path = ARTIFACTS / "cv_checkpoint.joblib"
    saved = None
    if checkpoint_path.exists():
        loaded = joblib.load(checkpoint_path)
        stored_fingerprint = loaded.get("fingerprint")
        same_data = stored_fingerprint is None or stored_fingerprint == fingerprint
        if loaded.get("version") == FEATURE_VERSION and same_data:
            saved = loaded
            print("Reusing saved base-model cross-validation", flush=True)
        else:
            print("Ignoring a cross-validation checkpoint from different data or features", flush=True)
    ensemble_ready = (
        saved is not None
        and saved.get("ensemble") == ENSEMBLE_PROTOCOL
        and saved.get("fingerprint") == fingerprint
    )
    if ensemble_ready:
        message_oof = saved["message_oof"]
        message_pop = saved["message_pop"]
        message_folds = saved["message_folds"]
        message_group = saved["message_group"]
        message_params = saved["message_params"]
        event_oof = saved["event_oof"]
        event_pop = saved["event_pop"]
        event_folds = saved["event_folds"]
        event_group = saved["event_group"]
        event_params = saved["event_params"]
    else:
        if saved:
            message_oof = saved["message_oof"]
            message_pop = _without_ensembles(saved["message_pop"])
            message_folds = saved["message_folds"]
            message_group = saved["message_group"]
            message_params = saved["message_params"]
            event_oof = saved["event_oof"]
            event_pop = _without_ensembles(saved["event_pop"])
            event_folds = saved["event_folds"]
            event_group = saved["event_group"]
            event_params = saved["event_params"]
        else:
            print("Cross-validating messages", flush=True)
            message_oof, message_pop, message_folds, message_group, message_params = _cv_bases(
                messages, people, "message", MESSAGE_OUTCOMES, "message_id", message_contents, message_lookup
            )
            print("Cross-validating events", flush=True)
            event_oof, event_pop, event_folds, event_group, event_params = _cv_bases(
                events, people, "event", EVENT_OUTCOMES, "option_id", event_contents, event_lookup
            )
        print("Nested message ensemble", flush=True)
        message_stack = _stack_pass(
            messages,
            message_oof,
            message_pop,
            message_folds,
            MESSAGE_OUTCOMES,
            "message_id",
            message_group,
            "message",
            message_params,
        )
        message_pop = pd.concat([message_pop, message_stack], ignore_index=True)
        print("Nested event ensemble", flush=True)
        event_stack = _stack_pass(
            events,
            event_oof,
            event_pop,
            event_folds,
            EVENT_OUTCOMES,
            "option_id",
            event_group,
            "event",
            event_params,
        )
        event_pop = pd.concat([event_pop, event_stack], ignore_index=True)
        joblib.dump(
            {
                "version": FEATURE_VERSION,
                "ensemble": ENSEMBLE_PROTOCOL,
                "fingerprint": fingerprint,
                "message_oof": message_oof,
                "message_pop": message_pop,
                "message_folds": message_folds,
                "message_group": message_group,
                "message_params": message_params,
                "event_oof": event_oof,
                "event_pop": event_pop,
                "event_folds": event_folds,
                "event_group": event_group,
                "event_params": event_params,
            },
            checkpoint_path,
        )

    message_llm, _ = _attach_llm(messages, message_pop, "message", "message_id", MESSAGE_OUTCOMES, message_folds, message_group)
    event_llm, _ = _attach_llm(events, event_pop, "event", "option_id", EVENT_OUTCOMES, event_folds, event_group)

    if "decision_id" not in message_pop.columns:
        message_pop["decision_id"] = message_pop["message_id"]
    if "decision_id" not in event_pop.columns:
        event_pop["decision_id"] = event_pop["option_id"]

    message_table = _decision_table(messages, message_pop, "message_id", MESSAGE_OUTCOMES)
    event_table = _decision_table(events, event_pop, "option_id", EVENT_OUTCOMES)
    message_table = pd.concat([message_table, message_llm], ignore_index=True, sort=False)
    event_table = pd.concat([event_table, event_llm], ignore_index=True, sort=False)

    print("Scoring segment-level models and the text ablation", flush=True)
    message_refit_params = select_text_params(message_lookup, "message_id", "message_id")
    event_refit_params = select_text_params(event_lookup, "event_id", "option_id")
    message_groups = group_folds_from_frame(messages, "message_id")
    event_groups = group_folds_from_frame(events, "event_id")
    message_extra, message_side = _benchmarks(
        message_lookup, message_groups, message_params, message_refit_params, "message", MESSAGE_SHIP_OUTCOME, "message_id", "message_id"
    )
    event_extra, event_side = _benchmarks(
        event_lookup, event_groups, event_params, event_refit_params, "event", EVENT_SHIP_OUTCOME, "option_id", "event_id"
    )
    message_table = pd.concat([message_table, message_extra], ignore_index=True, sort=False)
    event_table = pd.concat([event_table, event_extra], ignore_index=True, sort=False)

    metric_parts = [
        decision_metric_frame(message_table, domain="message"),
        decision_metric_frame(event_table, domain="event"),
    ]
    for outcome, task in MESSAGE_OUTCOMES:
        y = messages[outcome].to_numpy(dtype=float)
        segment = messages["segment"].to_numpy()
        for family in [name for name in list(FAMILIES) + ["stack", "nn_blend", "profile"] if name == "profile" or name in message_oof[outcome]]:
            if family == "profile":
                predicted = messages[LLM_COLUMNS[("message", outcome)]].to_numpy(dtype=float)
            else:
                predicted = message_oof[outcome][family]
            metric_parts.append(
                row_metric_frame(y, predicted, segment, model=family, domain="message", outcome=outcome, task=task)
            )
    for outcome, task in EVENT_OUTCOMES:
        y = events[outcome].to_numpy(dtype=float)
        segment = events["segment"].to_numpy()
        for family in [name for name in list(FAMILIES) + ["stack", "nn_blend", "profile"] if name == "profile" or name in event_oof[outcome]]:
            if family == "profile":
                predicted = events[LLM_COLUMNS[("event", outcome)]].to_numpy(dtype=float)
            else:
                predicted = event_oof[outcome][family]
            metric_parts.append(
                row_metric_frame(y, predicted, segment, model=family, domain="event", outcome=outcome, task=task)
            )
    side_metrics = []
    for domain, side in (("message", message_side), ("event", event_side)):
        if side.empty:
            continue
        ablation = side[side["model"] != "template_holdout"]
        holdout = side[side["model"] == "template_holdout"]
        if not ablation.empty:
            scored = decision_metric_frame(ablation, domain=domain)
            scored["level"] = "ablation"
            side_metrics.append(scored)
        if not holdout.empty:
            # Rank within the held-out fold. A template split does not keep every option of an event together.
            scored = decision_metric_frame(holdout, domain="message")
            scored["domain"] = domain
            scored["level"] = "template_holdout"
            side_metrics.append(scored)
    if side_metrics:
        metric_parts.extend(side_metrics)
    if cache_is_complete():
        print("Scoring the cached local instruction model", flush=True)
        metric_parts.append(
            metric_frames(messages, events, message_folds, event_folds, message_group, event_group)
        )
    else:
        print("Local instruction-model cache is incomplete, so that baseline is not in this metric table", flush=True)
    metrics = pd.concat(metric_parts, ignore_index=True, sort=False)
    metrics.to_csv(REPORTS / "metrics.csv", index=False)

    message_model, message_reason = choose_ship(metrics, "message", MESSAGE_SHIP_OUTCOME)
    event_model, event_reason = choose_ship(metrics, "event", EVENT_SHIP_OUTCOME)
    ship = {"message": message_model, "event": event_model}
    reasons = {"message": message_reason, "event": event_reason}
    print("Ship", ship, flush=True)
    bootstrap = {
        "message": bootstrap_regret(message_table, "message", MESSAGE_SHIP_OUTCOME, message_model),
        "event": bootstrap_regret(event_table, "event", EVENT_SHIP_OUTCOME, event_model),
    }
    _write_model_card(metrics, {**ship, "bootstrap": bootstrap}, reasons)
    _write_drivers(message_table, event_table, messages, events, ship)
    _llm_miss(message_table, messages)
    if cache_is_complete():
        from riverton.local_llm import _append_review

        _append_review()

    print("Refitting on all labeled rows", flush=True)
    error_sd = {}
    residuals = {}
    shipped_messages = message_table[
        (message_table["model"] == message_model) & (message_table["outcome"] == MESSAGE_SHIP_OUTCOME)
    ]
    for segment in ("A", "B", "C"):
        part = shipped_messages[shipped_messages["segment"] == segment]
        error = (part["y"] - part["p"]).to_numpy(dtype=float) if len(part) else np.array([])
        error_sd[segment] = float(np.nanstd(error)) if len(error) else 0.0
        residuals[segment] = error[np.isfinite(error)].tolist()
    print("Fitting the propensity sensitivity and the cluster assignments", flush=True)
    exposure = exposure_frame(bundle["message_exposures"], bundle["respondents"], bundle["messages"])
    summary = propensity_summary(exposure)
    weighted = _with_flags(weighted_content_table(exposure, summary["messenger_weights"]), "message")
    ipw_model = fit_segment_pipeline(weighted, "message", message_refit_params, "text", weighted=True)
    joblib.dump({"summary": summary, "ipw_model": ipw_model}, ARTIFACTS / "propensity.joblib")
    clusters, _cluster_metrics = assign_unlabeled(bundle["respondents"])
    clusters.to_csv(ARTIFACTS / "cluster_assignments.csv", index=False)
    artifact = {
        "message": _refit(messages, "message", MESSAGE_OUTCOMES, message_refit_params, "message_id"),
        "event": _refit(events, "event", EVENT_OUTCOMES, event_refit_params, "event_id"),
        "segment_models": {
            "message": {
                "segment_ridge": fit_segment_pipeline(message_lookup, "message", message_refit_params, "text", False),
                "segment_ridge_weighted": fit_segment_pipeline(message_lookup, "message", message_refit_params, "text", True),
            },
            "event": {
                "segment_ridge": fit_segment_pipeline(event_lookup, "event", event_refit_params, "text", False),
                "segment_ridge_weighted": fit_segment_pipeline(event_lookup, "event", event_refit_params, "text", True),
            },
        },
        "hist_mean": {
            "message": _hist_constants(messages, MESSAGE_SHIP_OUTCOME),
            "event": _hist_constants(events, EVENT_SHIP_OUTCOME),
        },
        "ship": ship,
        "reasons": reasons,
        "text_params": {"message": message_refit_params, "event": event_refit_params},
        "message_error_sd": error_sd,
        "message_residuals": residuals,
        "bootstrap": bootstrap,
        "seed": SEED,
        "version": FEATURE_VERSION,
        "ensemble": ENSEMBLE_PROTOCOL,
        "fingerprint": fingerprint,
    }
    joblib.dump(artifact, MODEL_PATH)
    message_table.to_csv(ARTIFACTS / "oof_message_means.csv", index=False)
    event_table.to_csv(ARTIFACTS / "oof_event_means.csv", index=False)
    (ARTIFACTS / "ship.json").write_text(
        json.dumps(
            {
                "ship": ship,
                "reasons": reasons,
                "text_params": artifact["text_params"],
                "bootstrap": bootstrap,
                "message_error_sd": error_sd,
                "ensemble": ENSEMBLE_PROTOCOL,
                "fingerprint": fingerprint,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {MODEL_PATH}", flush=True)
    return artifact


def main() -> None:
    train()


if __name__ == "__main__":
    main()
