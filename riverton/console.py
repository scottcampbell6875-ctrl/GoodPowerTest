"""Local review desk. It reads the submission files and does not score on its own."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from riverton.config import TARGETS, WEIGHTS
from riverton.contracts import (
    validate_clusters,
    validate_event_designs,
    validate_event_predictions,
    validate_message_picks,
    validate_message_predictions,
)
from riverton.paths import ARTIFACTS, REPORTS, ROOT, SUBMISSIONS
from riverton.runs import SUBMISSION_FILES, active_run_dir, resolve_run_dir, run_path

app = FastAPI(title="Riverton response desk")
TEMPLATE = Path(__file__).resolve().parent / "templates" / "desk.html"
_SCORE_GATE = threading.Condition()
_SCORE_BUSY = False
_SCORE_FAILURE = ""
_SCORE_RESULT: Path | None = None


def _files(out_dir: Path | None = None) -> dict[str, Path]:
    """Submission files for one run. The desk default is the practice submission."""
    return {name: run_path(name, out_dir) for name in SUBMISSION_FILES}


def _located(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path if path.exists() else None


def _input_records(raw: str | None) -> list[dict]:
    path = _located(raw)
    if path is None:
        return []
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    return json.loads(frame.to_json(orient="records"))


def _checklist(out_dir: Path | None = None) -> list[dict]:
    checks = []
    validators = {
        "message_predictions.csv": validate_message_predictions,
        "message_picks.csv": validate_message_picks,
        "event_option_predictions.csv": validate_event_predictions,
        "event_designs.csv": validate_event_designs,
        "cluster_assignments.csv": validate_clusters,
    }
    for name, validator in validators.items():
        path = _files(out_dir)[name]
        if not path.exists():
            checks.append({"file": name, "ok": False, "detail": "File is not written yet."})
            continue
        try:
            validator(pd.read_csv(path))
            checks.append({"file": name, "ok": True, "detail": "Matches the submission schema."})
        except Exception as exc:  # schema errors stay visible in the desk
            checks.append({"file": name, "ok": False, "detail": str(exc)})
    rankings = run_path("message_rankings.csv", out_dir)
    picks = _files(out_dir)["message_picks.csv"]
    if rankings.exists() and picks.exists():
        rank = pd.read_csv(rankings)
        chosen = pd.read_csv(picks)
        agree = True
        for row in chosen.itertuples(index=False):
            block = rank[rank["audience"] == row.target]
            if block.empty or block.sort_values("rank").iloc[0]["message_id"] != row.message_id:
                agree = False
        checks.append(
            {
                "file": "picks match rankings",
                "ok": agree,
                "detail": "The pick on screen is the first row of the ranking file." if agree else "Pick and ranking disagree.",
            }
        )
    return checks


def build_state(out_dir: Path | None = None) -> dict:
    ship = {}
    ship_path = ARTIFACTS / "ship.json"
    if ship_path.exists():
        ship = json.loads(ship_path.read_text(encoding="utf-8"))
    manifest = {}
    manifest_path = run_path("run_manifest.json", out_dir)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    messages = _input_records(manifest.get("messages"))
    events = _input_records(manifest.get("events"))
    metrics = _records(REPORTS / "metrics.csv")
    decision = [
        row for row in metrics
        if row.get("level") == "decision"
        and row.get("segment") in {"A", "B", "C", "A+B", "ALL"}
        and (
            (row.get("domain") == "message" and row.get("outcome") == "support_change")
            or (row.get("domain") == "event" and row.get("outcome") == "trust_change")
        )
    ]
    return {
        "ready": _files(out_dir)["message_picks.csv"].exists(),
        "run": str(out_dir or active_run_dir()),
        "ship": ship.get("ship", {}),
        "reasons": ship.get("reasons", {}),
        "weights": WEIGHTS,
        "targets": list(TARGETS),
        "manifest": manifest,
        "messages": messages,
        "events": events,
        "predictions": _records(_files(out_dir)["message_predictions.csv"]),
        "picks": _records(_files(out_dir)["message_picks.csv"]),
        "rankings": _records(run_path("message_rankings.csv", out_dir)),
        "tradeoffs": run_path("tradeoffs.md", out_dir).read_text(encoding="utf-8") if run_path("tradeoffs.md", out_dir).exists() else "",
        "option_predictions": _records(_files(out_dir)["event_option_predictions.csv"]),
        "option_rankings": _records(run_path("event_option_rankings.csv", out_dir)),
        "designs": _records(_files(out_dir)["event_designs.csv"]),
        "design_notes": run_path("design_notes.md", out_dir).read_text(encoding="utf-8") if run_path("design_notes.md", out_dir).exists() else "",
        "metrics": decision,
        "drivers": (REPORTS / "drivers.md").read_text(encoding="utf-8") if (REPORTS / "drivers.md").exists() else "",
        "quality": (REPORTS / "data_quality.md").read_text(encoding="utf-8") if (REPORTS / "data_quality.md").exists() else "",
        "clusters": _records(_files(out_dir)["cluster_assignments.csv"]),
        "cluster_report": (REPORTS / "cluster.md").read_text(encoding="utf-8") if (REPORTS / "cluster.md").exists() else "",
        "checklist": _checklist(out_dir),
        "scoring": _SCORE_BUSY,
    }


class RunRequest(BaseModel):
    messages: str
    events: str
    options: str
    out: str = str(SUBMISSIONS)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


@app.get("/api/state")
def state() -> dict:
    return build_state()


class DemoRequest(BaseModel):
    text: str
    messenger: str = "official"
    cta: str = "learn_more"
    description: str = ""
    event_type: str = "policy_announcement"
    severity: int = 1


def _existing_file(raw: str, label: str) -> Path:
    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"{label} needs a file path.")
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f"{label} file was not found.")
    return path


def _run_score(work, *, publish_deck: bool = True, result_dir: Path | None = None) -> dict:
    """Run one score. A second click waits for that score and then shows it."""
    global _SCORE_BUSY, _SCORE_FAILURE, _SCORE_RESULT
    with _SCORE_GATE:
        if _SCORE_BUSY:
            finished = _SCORE_GATE.wait_for(lambda: not _SCORE_BUSY, timeout=900)
            if not finished:
                raise HTTPException(status_code=409, detail="A score is still running. Wait for it to finish.")
            if _SCORE_FAILURE:
                raise HTTPException(status_code=400, detail=_SCORE_FAILURE)
            return build_state(_SCORE_RESULT)
        _SCORE_BUSY = True
        _SCORE_FAILURE = ""
    try:
        work()
        if publish_deck:
            try:
                from riverton.deck import write_deck

                write_deck()
            except Exception as exc:
                print(f"The briefing was not rewritten: {exc}", flush=True)
        _SCORE_RESULT = result_dir
    except HTTPException:
        raise
    except Exception as exc:
        _SCORE_FAILURE = str(exc)
        raise HTTPException(status_code=400, detail=_SCORE_FAILURE) from exc
    finally:
        with _SCORE_GATE:
            _SCORE_BUSY = False
            _SCORE_GATE.notify_all()
    return build_state(result_dir)


@app.post("/api/demo")
def demo(request: DemoRequest) -> dict:
    from riverton.demo_input import write_custom_bundle
    from riverton.paths import LIVE
    from riverton.pipeline import score_bundle

    def work() -> None:
        messages, events, options = write_custom_bundle(
            request.text,
            request.messenger,
            request.cta,
            request.description,
            request.event_type,
            request.severity,
        )
        score_bundle(messages, events, options, LIVE, publish=False)

    return _run_score(work, publish_deck=False, result_dir=LIVE)


@app.post("/api/run")
def run(request: RunRequest) -> dict:
    from riverton.pipeline import score_bundle

    def work() -> None:
        messages = _existing_file(request.messages, "Messages")
        events = _existing_file(request.events, "Events")
        options = _existing_file(request.options, "Prepared statements")
        score_bundle(messages, events, options, resolve_run_dir(request.out))

    return _run_score(work)


@app.get("/api/files/{name}")
def download(name: str):
    path = _files().get(name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="That submission file is not available.")
    return FileResponse(path, filename=name)


def main() -> None:
    import uvicorn

    uvicorn.run("riverton.console:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
