"""Contracts, weights, content splits, and the response-tag review."""

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import GroupKFold

from riverton.config import HOURS, TARGETS, WEIGHTS
from riverton.contracts import (
    MESSAGE_COLUMNS,
    EventDesign,
    SchemaError,
    validate_event_designs,
    validate_message_picks,
    validate_messages,
)
from riverton.design import (
    allowed_strategies,
    extract_facts,
    fact_clause,
    forbidden_reason,
    grounded_bodies,
    iter_actions,
    template_matches_tag,
)
from riverton.ensemble import iter_inner_indices
from riverton.evaluate import choose_ship
from riverton.fingerprint import relative_to_package
from riverton.language import audit_language
from riverton.local_llm import message_prompt, parse_prediction, profile_text
from riverton.modeling import SentenceIndicator, content_folds
from riverton.paths import CONFIG, DATA, ROOT
from riverton.policy import margin_bootstrap, pick_table, ranking_table, smallest_covering_k, tradeoff_lines, wide_scores
from riverton.tags import tag_naive, tag_reviewed


def test_weights_match_the_brief_and_the_yaml():
    assert WEIGHTS["A+B"] == {"A": 0.625, "B": 0.375, "C": 0.0}
    assert WEIGHTS["ALL"] == {"A": 0.5, "B": 0.3, "C": 0.2}
    assert abs(sum(WEIGHTS["A+B"].values()) - 1) < 1e-9
    assert abs(sum(WEIGHTS["ALL"].values()) - 1) < 1e-9
    document = yaml.safe_load((ROOT / "config" / "decision.yaml").read_text(encoding="utf-8"))
    assert document["weights"]["A+B"]["A"] == pytest.approx(0.625)
    assert document["weights"]["ALL"]["C"] == pytest.approx(0.2)
    assert document["hours"] == list(HOURS)
    assert CONFIG.name == "decision.yaml"


def test_content_folds_hold_out_whole_groups():
    groups = np.repeat(np.arange(12), 5)
    frame = pd.DataFrame({"group": groups, "row": np.arange(len(groups))})
    for train_index, test_index in content_folds(frame["group"].to_numpy(), n_splits=4):
        train_groups = set(frame.iloc[train_index]["group"])
        test_groups = set(frame.iloc[test_index]["group"])
        assert train_groups.isdisjoint(test_groups)
    real_groups = np.array(["m1", "m1", "m2", "m3", "m4", "m5", "m6"])
    folds = list(GroupKFold(n_splits=3).split(real_groups, groups=real_groups))
    assert len(folds) == 3


def test_naive_tagger_misses_a_credit_that_includes_a_denial():
    text = "Although we are not at fault, we will offer a one-time credit as a goodwill gesture."
    assert tag_naive(text, "official")[0] == "deflect"
    assert tag_reviewed(text, "official") == ("compensate", "defensive")


def test_templates_match_the_reviewed_tags():
    from riverton.config import STRATEGIES, TONES

    for strategy in STRATEGIES:
        if strategy == "no_comment":
            assert template_matches_tag("no_comment", "none")
            continue
        for tone in TONES:
            assert template_matches_tag(strategy, tone), (strategy, tone)


def test_program_caused_events_cannot_be_denied():
    description = (
        "Monthly energy charges rose 34%. A billing-system change made by the "
        "Clean Power Program caused the spike."
    )
    allowed = allowed_strategies("price_spike", description)
    assert "deflect" not in allowed
    assert "apologize_and_act" in allowed
    actions = iter_actions("price_spike", description)
    assert all(action["strategy"] != "deflect" for action in actions)
    assert any(action["strategy"] == "no_comment" and action["response_hours"] is None for action in actions)


def test_design_schema_rejects_illegal_silence():
    frame = pd.DataFrame(
        [
            {
                "event_id": "EVT-1",
                "target": "A",
                "strategy": "no_comment",
                "messenger": "official",
                "tone": "factual",
                "response_hours": 4,
                "response_text": "No public statement was issued.",
            }
        ]
    )
    with pytest.raises(SchemaError):
        validate_event_designs(frame)
    legal = EventDesign(
        event_id="EVT-1",
        target="A",
        strategy="explain_with_data",
        messenger="expert",
        tone="factual",
        response_hours=4,
        response_text="Here is a full breakdown of what happened, with data and sources.",
    )
    assert legal.response_hours == 4


def test_picks_must_cover_every_target_in_order():
    frame = pd.DataFrame({"target": ["ALL", "A", "A+B"], "message_id": ["m", "m", "m"]})
    with pytest.raises(SchemaError):
        validate_message_picks(frame)
    ordered = pd.DataFrame({"target": list(TARGETS), "message_id": ["m1", "m2", "m3"]})
    validate_message_picks(ordered)


def test_sentence_indicator_ignores_a_held_out_sentence():
    model = SentenceIndicator().fit(pd.DataFrame({"text": ["Keep this sentence. Shared one."]}))
    assert "Hold this sentence." not in model.vocabulary_
    assert "Shared one." in model.vocabulary_
    encoded = model.transform(pd.DataFrame({"text": ["Hold this sentence. Shared one."]}))
    assert encoded.shape[1] == len(model.vocabulary_)
    assert encoded.sum() == 1


def test_language_audit_matches_the_files():
    notes = audit_language(
        pd.read_csv(DATA / "messages_train.csv"),
        pd.read_csv(DATA / "messages_practice.csv"),
        pd.read_csv(DATA / "event_options_train.csv"),
        pd.read_csv(DATA / "event_options_practice.csv"),
        pd.read_csv(DATA / "message_exposures.csv"),
        pd.read_csv(DATA / "event_exposures.csv"),
        pd.read_csv(DATA / "respondents.csv"),
    )
    assert notes["practice_sentences"] == 134
    assert notes["practice_sentences_seen_in_training"] == 131
    assert notes["hours_at_72"] == 21
    assert 72 in notes["spoken_hours"]
    assert notes["smallest_message_segment_cell"] == 4


def test_constrained_statements_drop_unauthorized_promises():
    price = (
        "Monthly energy charges in Riverton rose 34% in March. "
        "A billing-system change made by the Clean Power Program caused the spike."
    )
    storm = "A severe storm knocked out power to 297 Riverton homes for up to 12 hours."
    battery = (
        "A battery storage unit installed by the program overheated near Riverton Elementary; "
        "1041 people were evacuated."
    )
    credit = 'The office said: "Affected customers will receive an automatic credit on their next statement."'
    assert forbidden_reason(credit, price, "price_spike")
    assert forbidden_reason(credit, storm, "outage")
    assert forbidden_reason("The site is safe to reopen at noon.", battery, "safety_incident")
    assert forbidden_reason("Our equipment failed.", storm, "outage")
    for description, event_type in ((price, "price_spike"), (storm, "outage"), (battery, "safety_incident")):
        for action in iter_actions(event_type, description):
            lowered = action["text"].lower()
            assert "credit" not in lowered
            assert "site is safe" not in lowered
            assert "equipment failure" not in lowered
            assert "concrete steps" not in lowered
    bare = "Here are the facts, with the numbers, so you can judge for yourself."
    assert forbidden_reason(bare, "The program changed its policy in January.", "policy_change")
    prefixed = (
        '1 hour after the news broke, the office said: "Here are the facts, with the numbers, '
        'so you can judge for yourself. The program will require heat pumps in January."'
    )
    assert forbidden_reason(prefixed, "The program will require heat pumps in January.", "policy_change")
    shows = (
        '1 hour after the news broke, the office said: "The data clearly shows the program is working. '
        'The program will require heat pumps in January."'
    )
    assert forbidden_reason(shows, "The program will require heat pumps in January.", "policy_change")
    numbered = '1 hour after the news broke, the office said: "Here are the facts, with the numbers. Charges rose 34%."'
    assert forbidden_reason(numbered, "Charges rose 34% in March.", "price_spike") is None
    assert forbidden_reason("We are taking concrete steps this week.", storm, "outage")
    price_full = (
        "Monthly energy charges in Riverton rose 34% in March, the program's largest jump since launch. "
        "A billing-system change made by the Clean Power Program caused the spike."
    )
    assert "billing-system" in fact_clause(price_full)
    assert extract_facts(price_full, "price_spike")["responsibility"] == "program"
    assert extract_facts(price_full, "price_spike")["compensation"] == "unknown"
    weak = (
        "We know this is worrying. Here are the facts, with the numbers, so you can judge for yourself. "
        "Monthly energy charges in Riverton rose 34% in March, the program's largest jump since launch."
    )
    assert forbidden_reason(weak, price_full, "price_spike")
    assert forbidden_reason(grounded_bodies(price_full, "price_spike")[0], price_full, "price_spike") is None
    meeting = "Please join us at an open community meeting to share your concerns. The program will require heat pumps in January."
    assert forbidden_reason(meeting, "The program will require heat pumps in all new construction, effective in January.", "policy_announcement")
    rumor = "A viral post falsely claims heat pumps do not work in winter and that the program will raise taxes."
    repeated = "A viral post claims heat pumps do not work in winter and that the program will raise taxes."
    assert forbidden_reason(repeated, rumor, "misinformation_viral")
    assert forbidden_reason(grounded_bodies(rumor, "misinformation_viral")[0], rumor, "misinformation_viral") is None
    assert any("acknowledge our responsibility" in action["text"] for action in iter_actions("price_spike", price))
    listed = "The crew will repair the damaged line."
    allowed_steps = (
        "We understand this is hard. We are taking concrete steps this week. "
        "The crew will repair the damaged line."
    )
    assert forbidden_reason(allowed_steps, listed, "outage") is None


def _decision_rows(scores: dict[str, float]) -> pd.DataFrame:
    rows = []
    for model, regret in scores.items():
        for segment in ("A", "B", "C"):
            rows.append(
                {
                    "model": model,
                    "domain": "message",
                    "outcome": "support_change",
                    "segment": segment,
                    "level": "decision",
                    "regret": regret,
                    "spearman": 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_a_worse_blend_does_not_ship():
    worse = _decision_rows(
        {
            "ridge": 0.20,
            "lgbm": 0.30,
            "mlp": 0.25,
            "segment_ridge": 0.18,
            "hist_mean": 0.40,
            "stack": 0.19,
            "nn_blend": 0.22,
        }
    )
    assert choose_ship(worse, "message", "support_change")[0] == "segment_ridge"
    better = _decision_rows(
        {
            "ridge": 0.20,
            "lgbm": 0.30,
            "mlp": 0.25,
            "segment_ridge": 0.18,
            "hist_mean": 0.40,
            "stack": 0.19,
            "nn_blend": 0.10,
        }
    )
    assert choose_ship(better, "message", "support_change")[0] == "nn_blend"


def test_inner_ensemble_rows_exclude_the_outer_test_groups():
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"])
    train_index, test_index = content_folds(groups, n_splits=3)[0]
    held = set(test_index.tolist())
    for inner_train, inner_test in iter_inner_indices(train_index, groups[train_index], n_splits=3):
        assert held.isdisjoint(inner_train.tolist())
        assert held.isdisjoint(inner_test.tolist())
        assert set(inner_train.tolist()).isdisjoint(inner_test.tolist())
        assert set(inner_train.tolist()).issubset(set(train_index.tolist()))
        assert set(inner_test.tolist()).issubset(set(train_index.tolist()))


def test_shortlist_keeps_the_full_ranking_winner():
    rows = []
    for index in range(30):
        rows.append({"item": f"c{index}", "segment": "A", "pred": 30 - index})
        rows.append({"item": f"c{index}", "segment": "B", "pred": index})
        rows.append({"item": f"c{index}", "segment": "C", "pred": 15 - abs(index - 15)})
    wide = wide_scores(pd.DataFrame(rows), "item", "pred")
    winners = [wide[target].idxmax() for target in TARGETS]
    assert smallest_covering_k(wide, winners, sizes=(1,)) == 1
    assert smallest_covering_k(wide, ["c20"], sizes=(1, 5)) is None
    assert smallest_covering_k(wide, ["c20"], sizes=(25,)) == 25


def test_local_llm_prompt_has_the_profile_and_no_outcomes():
    prompt = message_prompt(
        profile_text(),
        {
            "segment": "B",
            "messenger": "peer",
            "cta": "share",
            "word_count": "40",
            "text": "Neighbors in Riverton are comparing this winter's bills.",
        },
    )
    assert "Rooted Skeptics" in prompt
    assert "Neighbors in Riverton are comparing this winter's bills." in prompt
    assert "respondent_id" not in prompt
    assert "observed" not in prompt.lower()
    parsed, note = parse_prediction('Here you go: {"support_change": 4, "sentiment": 0.2, "engaged": 80}', ("support_change", "sentiment", "engaged"))
    assert parsed == {"support_change": 3.0, "sentiment": 0.2, "engaged": 0.8}
    assert note
    assert parse_prediction("not json", ("support_change",))[0] is None


def _message_wide(scores: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows = []
    for message_id, values in scores.items():
        for segment, score in values.items():
            rows.append({"message_id": message_id, "segment": segment, "pred": score})
    return wide_scores(pd.DataFrame(rows), "message_id", "pred")


def test_zero_messages_are_rejected_before_ranking():
    empty = pd.DataFrame(columns=MESSAGE_COLUMNS)
    with pytest.raises(SchemaError, match="at least one message"):
        validate_messages(empty)
    blank = pd.DataFrame(columns=["A", "B", "C"])
    with pytest.raises(ValueError, match="at least one message"):
        tradeoff_lines(blank)
    with pytest.raises(ValueError, match="at least one message"):
        margin_bootstrap(blank, {})
    with pytest.raises(ValueError, match="at least one message"):
        ranking_table(blank, "message_id")


def test_one_message_is_selected_without_a_runner_up():
    wide = _message_wide({"MSG-ONLY": {"A": 0.4, "B": -0.2, "C": 0.1}})
    residuals = {"A": [0.2, -0.1], "B": [0.1], "C": [0.0]}
    lines = tradeoff_lines(wide, residuals=residuals)
    assert len(lines) == 3
    assert all("MSG-ONLY" in line for line in lines)
    assert all("only message" in line for line in lines)
    assert all("ahead of" not in line for line in lines)
    stats = margin_bootstrap(wide, residuals)
    assert stats["A"]["comparable"] is False
    assert set(pick_table(wide)["message_id"]) == {"MSG-ONLY"}
    assert len(ranking_table(wide, "message_id")) == 5


def test_several_messages_keep_a_runner_up_margin():
    wide = _message_wide(
        {
            "MSG-1": {"A": 0.8, "B": 0.1, "C": 0.1},
            "MSG-2": {"A": 0.2, "B": 0.7, "C": 0.2},
        }
    )
    lines = tradeoff_lines(wide, residuals={"A": [0.05], "B": [0.05], "C": [0.05]})
    assert all("ahead of" in line for line in lines)
    assert "only message" not in " ".join(lines)
    stats = margin_bootstrap(wide, {"A": [0.05], "B": [0.05], "C": [0.05]})
    assert stats["A"]["comparable"] is True
    assert stats["A"]["high"] >= stats["A"]["low"]


def test_desk_and_slides_follow_the_active_run(tmp_path):
    from riverton.console import build_state
    from riverton.deck import picks_text
    from riverton.paths import ARTIFACTS
    from riverton.runs import POINTER, activate_run, run_path

    live = tmp_path / "live_results"
    reports = live / "reports"
    reports.mkdir(parents=True)
    pd.DataFrame(
        {"target": ["A", "A+B", "ALL"], "message_id": ["MSG-LIVE", "MSG-LIVE", "MSG-LIVE"]}
    ).to_csv(live / "message_picks.csv", index=False)
    pd.DataFrame(
        [
            {
                "message_id": "MSG-LIVE",
                "audience": audience,
                "score": 0.5,
                "rank": 1,
                "text": "A single live message for the desk.",
                "messenger": "official",
                "cta": "learn",
            }
            for audience in ("A", "B", "C", "A+B", "ALL")
        ]
    ).to_csv(reports / "message_rankings.csv", index=False)
    (reports / "tradeoffs.md").write_text(
        "A: pick MSG-LIVE with weighted score 0.500. It is the only message, so there is no runner-up.\n",
        encoding="utf-8",
    )
    (reports / "run_manifest.json").write_text(
        '{"messages": "data/messages_practice.csv", "events": "data/events_practice.csv", "out": "live_results"}',
        encoding="utf-8",
    )
    assert run_path("message_picks.csv", live) == live / "message_picks.csv"
    assert run_path("tradeoffs.md", live) == reports / "tradeoffs.md"
    assert run_path("tradeoffs.md", live) != ARTIFACTS.parent / "reports" / "tradeoffs.md"
    previous = POINTER.read_text(encoding="utf-8") if POINTER.exists() else None
    try:
        activate_run(live)
        state = build_state()
        assert [row["message_id"] for row in state["picks"]] == ["MSG-LIVE", "MSG-LIVE", "MSG-LIVE"]
        assert "MSG-LIVE" in state["tradeoffs"]
        assert "MSG-B69C" not in state["tradeoffs"]
        slide = picks_text()
        assert "MSG-LIVE" in slide
        assert "MSG-B69C" not in slide
        checklist = {item["file"]: item["ok"] for item in state["checklist"]}
        assert checklist["picks match rankings"]
    finally:
        if previous is None:
            POINTER.unlink(missing_ok=True)
        else:
            POINTER.write_text(previous, encoding="utf-8")


def test_typed_demo_writes_one_message_and_one_incident(tmp_path):
    from riverton.demo_input import write_custom_bundle
    from riverton.prepare import load_score_bundle

    messages, events, options = write_custom_bundle(
        "  Neighbors can join without buying panels.  ",
        "peer",
        "learn_more",
        "A billing-system change made by the Clean Power Program raised March bills by 34 percent.",
        "price_spike",
        3,
        tmp_path,
    )
    bundle = load_score_bundle(messages, events, options)
    assert list(bundle["messages"]["message_id"]) == ["MSG-LIVE"]
    assert bundle["messages"]["word_count"].iloc[0] == 6
    assert list(bundle["events"]["event_id"]) == ["EVT-LIVE"]
    assert bundle["options"].empty
    message_only, empty_events, empty_options = write_custom_bundle(
        "Neighbors can check the program online.",
        "official",
        "learn_more",
        directory=tmp_path / "message-only",
    )
    message_bundle = load_score_bundle(message_only, empty_events, empty_options)
    assert message_bundle["events"].empty
    assert message_bundle["options"].empty
    with pytest.raises(ValueError, match="Type a message"):
        write_custom_bundle("   ", "peer", "learn_more", directory=tmp_path)
    with pytest.raises(ValueError, match="at least two words"):
        write_custom_bundle("Hi", "peer", "share", directory=tmp_path)
    with pytest.raises(ValueError, match="sentence"):
        write_custom_bundle(
            "Please join this program.",
            "peer",
            "share",
            "Bills rose.",
            directory=tmp_path,
        )
    with pytest.raises(ValueError, match="How serious"):
        write_custom_bundle(
            "Please join this program.",
            "peer",
            "share",
            "A billing change made by the program raised March bills by 34 percent.",
            "price_spike",
            9,
            tmp_path,
        )


def test_run_folder_cannot_replace_training_notes():
    from riverton.runs import resolve_run_dir

    assert resolve_run_dir("live").name == "live"
    assert resolve_run_dir("submissions").name == "submissions"
    with pytest.raises(ValueError, match="Training notes"):
        resolve_run_dir("reports")
    with pytest.raises(ValueError, match="typed example"):
        resolve_run_dir("live/inbox")
    with pytest.raises(ValueError, match="inside this project"):
        resolve_run_dir(r"C:\Windows")


def test_live_reports_stay_out_of_the_training_folder(tmp_path):
    from riverton.paths import REPORTS
    from riverton.runs import write_run_text

    marker = "live-isolation-marker"
    write_run_text(tmp_path / "live", "tradeoffs.md", marker + "\n")
    shared = REPORTS / "tradeoffs.md"
    if shared.exists():
        assert marker not in shared.read_text(encoding="utf-8")
    assert marker in (tmp_path / "live" / "reports" / "tradeoffs.md").read_text(encoding="utf-8")


def test_local_model_miss_is_a_real_prediction():
    from riverton.local_llm import prediction_failure_lines

    text = "\n".join(prediction_failure_lines())
    assert "MSG-5D9E" in text
    assert "predicted support_change 1" in text
    assert "-0.627" in text


def test_manifest_paths_stay_inside_the_package():
    text = relative_to_package(DATA / "messages_practice.csv")
    assert text == "data/messages_practice.csv"
    assert ":" not in text
