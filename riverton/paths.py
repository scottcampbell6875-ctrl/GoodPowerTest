from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
SUBMISSIONS = ROOT / "submissions"
LIVE = ROOT / "live"
TEMPLATES = ROOT / "submission_templates"
CONFIG = ROOT / "config" / "decision.yaml"
SLIDES = ROOT / "slides"
MODEL_PATH = ARTIFACTS / "model.joblib"

for _directory in (ARTIFACTS, REPORTS, SUBMISSIONS, SLIDES):
    _directory.mkdir(parents=True, exist_ok=True)
