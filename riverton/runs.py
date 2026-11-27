"""Keep practice and live scores in separate directories.

Practice files stay in submissions/. A live run stays in live/. Neither run writes
into the shared training reports. The console, the briefing, and the exports read
whichever of those directories was scored last.
"""

from __future__ import annotations

import json
from pathlib import Path

from riverton.paths import ARTIFACTS, ROOT, SUBMISSIONS

SUBMISSION_FILES = (
    "message_predictions.csv",
    "message_picks.csv",
    "event_option_predictions.csv",
    "event_designs.csv",
    "cluster_assignments.csv",
)
RUN_REPORTS = (
    "message_rankings.csv",
    "event_option_rankings.csv",
    "tradeoffs.md",
    "design_notes.md",
    "run_manifest.json",
    "rerank_benchmark.md",
    "rerank_benchmark.json",
    "propensity.md",
)
POINTER = ARTIFACTS / "active_run.json"


def portable_path(path: Path) -> str:
    """Package-relative path when the file lives in this folder, otherwise an absolute path."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


_BLOCKED_ROOTS = {
    "reports",
    "artifacts",
    "data",
    "slides",
    "riverton",
    "tests",
    "config",
    "submission_templates",
}


def resolve_run_dir(raw: str) -> Path:
    """A folder this desk may write. Training notes, data, and the model are off limits."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Choose a folder for the results. submissions and live are the usual choices.")
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError:
        raise ValueError("Save the run inside this project folder.") from None
    if not relative.parts or relative.parts[0] in _BLOCKED_ROOTS or resolved == ROOT:
        raise ValueError("Choose submissions, live, or a new folder. Training notes and the model stay untouched.")
    inbox = (ROOT / "live" / "inbox").resolve()
    if resolved == inbox or inbox in resolved.parents:
        raise ValueError("That folder holds the typed example. Save the score in live or submissions.")
    if resolved.exists() and not resolved.is_dir():
        raise ValueError("The save location is a file. Choose a folder.")
    return resolved


def activate_run(out_dir: Path) -> None:
    """Point the console, slides, and exports at this run."""
    resolved = Path(out_dir).resolve()
    try:
        stored = resolved.relative_to(ROOT).as_posix()
    except ValueError:
        stored = str(resolved)
    POINTER.write_text(json.dumps({"out": stored}, indent=2) + "\n", encoding="utf-8")


def active_run_dir() -> Path:
    if POINTER.exists():
        payload = json.loads(POINTER.read_text(encoding="utf-8"))
        raw = str(payload.get("out") or "").strip()
        if raw:
            path = Path(raw)
            if not path.is_absolute():
                path = ROOT / path
            if path.exists():
                return path
    return SUBMISSIONS


def run_path(name: str, out_dir: Path | None = None) -> Path:
    """A prediction file or a report that belongs to one run and no other."""
    root = active_run_dir() if out_dir is None else Path(out_dir)
    if name in RUN_REPORTS:
        return root / "reports" / name
    return root / name


def report_dir(out_dir: Path) -> Path:
    path = Path(out_dir) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_run_text(out_dir: Path, name: str, text: str) -> None:
    """Write a report inside this run. Practice and live do not share the file."""
    if not text.endswith("\n"):
        text += "\n"
    report_dir(out_dir).joinpath(name).write_text(text, encoding="utf-8")


def write_run_frame(out_dir: Path, name: str, frame) -> None:
    report_dir(out_dir).joinpath(name).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(report_dir(out_dir) / name, index=False)
