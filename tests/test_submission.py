"""The written submission files match the templates and the desk."""

from pathlib import Path

import pandas as pd
import pytest

from riverton.console import build_state
from riverton.contracts import (
    validate_clusters,
    validate_event_designs,
    validate_event_predictions,
    validate_message_picks,
    validate_message_predictions,
)
from riverton.paths import SUBMISSIONS


pytestmark = pytest.mark.skipif(
    not (SUBMISSIONS / "message_picks.csv").exists(),
    reason="Score the practice set before checking submission files.",
)


def test_submission_files_match_the_contract():
    predictions = pd.read_csv(SUBMISSIONS / "message_predictions.csv")
    picks = pd.read_csv(SUBMISSIONS / "message_picks.csv")
    options = pd.read_csv(SUBMISSIONS / "event_option_predictions.csv")
    designs = pd.read_csv(SUBMISSIONS / "event_designs.csv")
    clusters = pd.read_csv(SUBMISSIONS / "cluster_assignments.csv")
    validate_message_predictions(predictions)
    validate_message_picks(picks)
    validate_event_predictions(options)
    validate_event_designs(designs)
    validate_clusters(clusters)
    assert len(predictions) == 60
    assert len(options) == 75
    assert len(designs) == 15
    assert set(clusters["assigned_segment"]) <= {"A", "B", "C", "NEW"}
    assert (clusters["assigned_segment"] == "NEW").any()


def test_desk_shows_the_same_picks_as_the_csv():
    state = build_state()
    picks = pd.read_csv(SUBMISSIONS / "message_picks.csv")
    shown = pd.DataFrame(state["picks"])[["target", "message_id"]]
    pd.testing.assert_frame_equal(
        shown.reset_index(drop=True),
        picks.reset_index(drop=True),
        check_dtype=False,
    )
    checklist = {item["file"]: item["ok"] for item in state["checklist"]}
    assert checklist["message_picks.csv"]
    assert checklist["picks match rankings"]
