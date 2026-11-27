# Riverton Clean Power

Riverton Clean Power scores short messages and public statements for three resident groups, then recommends what to send. The data is synthetic. Riverton, its residents, and the events are fictional.

A message is chosen to raise expected support. An event statement is chosen to raise expected trust. The score for a group is the average prediction over every labeled resident in that group.

The audiences are:

| Audience | Who is in it | Weights |
| --- | --- | --- |
| Homeowners (A) | About half of residents | 100% A |
| Homeowners + skeptics (A+B) | A and B together | 62.5% A, 37.5% B |
| Everyone (ALL) | All three groups | 50% A, 30% B, 20% C |

Segment B is rooted skeptics (about 30%). Segment C is young climate renters (about 20%). Profiles are in `segment_profiles.md`. Column definitions are in `data_dictionary.md`.

Run every command from this folder, the one that contains `riverton/` and `data/`.

## Requirements

- Python 3.11 or newer
- The packages in `requirements.lock`

No GPU is required. Scoring and the review desk stay on this machine. Nothing in the score command or the desk sends files to Claude or GPT.

`requirements.lock` pins the versions this package was trained and scored with. `requirements.txt` lists the same packages with minimum versions. A clean install should use the lock file.

| Package | Used for |
| --- | --- |
| pandas, numpy, scipy | Tables and numeric work |
| scikit-learn, lightgbm | The models that score messages and events |
| joblib | Loading the saved model |
| pydantic, pyyaml | Input checks and `config/decision.yaml` |
| fastapi, uvicorn | The local review desk |
| reportlab | The briefing PDF |
| pytest | Tests |

`torch` and `transformers` are not required. They are only used if you regenerate the local instruction-model comparison (`Qwen/Qwen2.5-1.5B-Instruct`). That comparison is already cached and is not the model that picks a message.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock
```

The trained model is already in `artifacts/model.joblib`, with `artifacts/propensity.joblib`, `artifacts/cluster_assignments.csv`, and `artifacts/ship.json`. You do not need to train again to run or test the app.

## Run the app

### 1. Open the review desk

This is the screen for reading the recommendation, the event statements, and the files.

```powershell
python -m riverton.console
```

Then open http://127.0.0.1:8000.

1. Choose an audience at the top: **Homeowners**, **Homeowners + skeptics**, or **Everyone**. The left and right arrow keys do the same thing.
2. Open **Messages**. The row marked **Send this** is the message for that audience. Click a row to read the full text.
3. Open **Events**. Choose the incident, read what happened, then read **We would publish this**.
4. Open **Files** to download the scored CSVs, or to score a new set of files.

The desk reads the run that was scored last. It does not calculate a second score of its own. It opens on the practice submission in `submissions/`.

Stop the desk with Ctrl+C in the terminal.

### 2. Score the practice files

This writes the practice recommendations into `submissions/` and refreshes the briefing PDF.

```powershell
python -m riverton.cli --messages data/messages_practice.csv --events data/events_practice.csv --options data/event_options_practice.csv --out submissions
```

Those three paths are also the defaults, so this does the same thing:

```powershell
python -m riverton.cli
```

You should then have:

- `submissions/message_predictions.csv`
- `submissions/message_picks.csv`
- `submissions/event_option_predictions.csv`
- `submissions/event_designs.csv`
- `submissions/cluster_assignments.csv`
- `submissions/reports/` for rankings, trade-offs, design notes, and `run_manifest.json`
- `slides/riverton_briefing.pdf`

### 3. Score a live demonstration

Use `--live` when someone hands you a new trio of files. The results go to `live/` and do not change `submissions/` or the training notes in `reports/`.

```powershell
python -m riverton.cli --messages path\to\messages.csv --events path\to\events.csv --options path\to\options.csv --live
```

The new files must use the same columns as the practice files. A file with no messages is rejected before scoring. A file with one message is selected, and the app does not look for a second-place message.

The desk can also score from the page. **Type a live example** scores one message in the box under the button and does not replace the practice results. A message needs at least two words. Add what happened, in a full sentence, only when you also want a statement. That custom score is saved in `live/`. A second click waits until the first score finishes. **Score as a live test** scores the file paths in the form, writes to `live/`, and then the tables follow that run.

After it finishes, the screen follows that run. Refresh the desk if it was already open. Scoring one typed message is usually about a minute. An incident takes longer.

### 4. Train only if the model file is missing

Skip this if `artifacts/model.joblib` is already there. Training refits every model and takes a long time.

```powershell
python -m riverton.train
```

## Test

From this same folder:

```powershell
python -m pytest
```

A passing run prints a dot for each test and ends with the count of passed tests. No model download and no GPU are required. The tests use the code and the files already in this folder.

To run one file:

```powershell
python -m pytest tests/test_core.py -q
python -m pytest tests/test_submission.py -q
```

`tests/test_submission.py` checks the practice files in `submissions/`. Score the practice set first if that folder has not been written yet. If `submissions/message_picks.csv` is missing, those checks are skipped rather than failed.

What the tests cover:

- The audience weights above are the ones the code uses.
- Held-out testing keeps a whole message, or a whole event, out of training together.
- A statement that invents a credit, a meeting, a reopening, or a cause the description does not support is rejected.
- Zero messages are rejected. One message is selected without a runner-up.
- A live output folder does not write into the shared training reports.
- The desk shows the same message picks as `message_picks.csv`.

## Project layout

| Path | What it is |
| --- | --- |
| `riverton/` | Scoring, training, statement checks, and the review desk |
| `riverton/cli.py` | Score a message, event, and option trio |
| `riverton/console.py` | Local desk at http://127.0.0.1:8000 |
| `riverton/train.py` | Refit the models and write training notes |
| `data/` | Training and practice CSVs |
| `config/decision.yaml` | Audience weights, outcomes, and allowed statement fields |
| `submission_templates/` | Empty files with the required columns |
| `tests/` | Pytest checks |
| `artifacts/model.joblib` | The model the score command loads |
| `submissions/` | Practice scores. This is the set to hand in. |
| `live/` | A live demonstration. Created only when you pass `--live`. Not kept in git. |
| `reports/` | Training notes: metrics, model card, data checks. A score run does not overwrite these. |
| `slides/riverton_briefing.pdf` | The briefing, rebuilt from the run that just finished. Not kept in git. |

`artifacts/ship.json` names the message model and the event model. The choice is the lowest regret on held-out content. Regret is how much worse the pick is than the true best item. A blend is used only when its regret is lower than every single model.

The profile rubric and the local instruction model are comparisons. They are not the model that picks the message.

## How a score is chosen

Messages are ranked by predicted `support_change`. Events are ranked by predicted `trust_change`. For a multi-group audience, each resident's prediction is averaged with the weights in the table above.

Statements are built from the event description. A sentence that adds a credit, a meeting, a reopening, or a cause the description does not support is dropped. The model scores the sentence that remains, and that scored sentence is the one written to `event_designs.csv`.
