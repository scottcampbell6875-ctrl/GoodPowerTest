"""One command for a practice-format or live bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from riverton.paths import DATA, LIVE, SUBMISSIONS
from riverton.pipeline import score_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Score messages and events and write submission files.")
    parser.add_argument("--messages", type=Path, default=DATA / "messages_practice.csv")
    parser.add_argument("--events", type=Path, default=DATA / "events_practice.csv")
    parser.add_argument("--options", type=Path, default=DATA / "event_options_practice.csv")
    parser.add_argument("--out", type=Path, default=SUBMISSIONS, help="Practice output directory. Default: submissions.")
    parser.add_argument("--live", action="store_true", help="Write to the live directory and leave submissions unchanged.")
    args = parser.parse_args()
    out = LIVE if args.live else args.out
    score_bundle(args.messages, args.events, args.options, out)
    from riverton.deck import write_deck

    deck_path = write_deck()
    print(f"Wrote submission files to {out}")
    print(f"Wrote run reports to {out / 'reports'}")
    print(f"Wrote {deck_path}")


if __name__ == "__main__":
    main()
