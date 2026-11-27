"""Build the briefing PDF from the training reports and the active scored run."""

from __future__ import annotations

import json
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from riverton.paths import ARTIFACTS, REPORTS, SLIDES
from riverton.runs import run_path

PAGE = landscape(letter)
INK = colors.HexColor("#1c2b33")
MUTED = colors.HexColor("#5c6b73")
RULE = colors.HexColor("#d5ddd8")
BAND = colors.HexColor("#1f3a4d")
PAPER = colors.HexColor("#f7f4ee")


def _read_text(path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="Times-Bold", fontSize=9, leading=12, textColor=BAND
        ),
        "title": ParagraphStyle(
            "title", fontName="Times-Bold", fontSize=22, leading=26, textColor=INK, spaceAfter=8
        ),
        "body": ParagraphStyle(
            "body", fontName="Times-Roman", fontSize=11, leading=15, textColor=INK, alignment=TA_LEFT, spaceAfter=6
        ),
        "fine": ParagraphStyle(
            "fine", fontName="Times-Italic", fontSize=9, leading=12, textColor=MUTED, spaceBefore=4
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="Times-Roman", fontSize=11, leading=14, textColor=INK, leftIndent=12, spaceAfter=3
        ),
    }


def metric_table() -> list[list[str]]:
    path = REPORTS / "metrics.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    decision = frame[(frame["level"] == "decision") & (frame["segment"].isin(["A", "B", "C"]))]
    decision = decision[
        ((decision["domain"] == "message") & (decision["outcome"] == "support_change"))
        | ((decision["domain"] == "event") & (decision["outcome"] == "trust_change"))
    ]
    summary = (
        decision.groupby(["domain", "model"], as_index=False)
        .agg(regret=("regret", "mean"), spearman=("spearman", "mean"), top1=("top1", "mean"))
        .sort_values(["domain", "regret"])
    )
    rows = [["Task", "Model", "Regret", "Spearman", "Top-1"]]
    for row in summary.itertuples(index=False):
        rows.append([row.domain, row.model, f"{row.regret:.3f}", f"{row.spearman:.3f}", f"{row.top1:.0%}"])
    return rows


def ship_line() -> str:
    path = ARTIFACTS / "ship.json"
    if not path.exists():
        return "The ship choice is written at the end of training."
    payload = json.loads(path.read_text(encoding="utf-8"))
    ship = payload["ship"]
    reasons = payload["reasons"]
    return (
        f"Messages ship with {ship['message']}. {reasons['message']} "
        f"Events ship with {ship['event']}. {reasons['event']}"
    )


def picks_text() -> str:
    path = run_path("message_picks.csv")
    rankings = run_path("message_rankings.csv")
    if not path.exists() or not rankings.exists():
        return "Picks appear after the score command."
    picks = pd.read_csv(path)
    ranks = pd.read_csv(rankings)
    blocks = []
    for pick in picks.itertuples(index=False):
        chosen = ranks[(ranks["message_id"] == pick.message_id) & (ranks["audience"] == pick.target)]
        score = f"{float(chosen.iloc[0]['score']):.3f}" if len(chosen) else ""
        text = str(chosen.iloc[0]["text"]) if len(chosen) and "text" in chosen.columns else ""
        blocks.append(f"{pick.target} · {pick.message_id} · {score}\n{text[:500]}")
    tradeoffs = _read_text(run_path("tradeoffs.md")).strip()
    if tradeoffs:
        blocks.append(tradeoffs)
    return "\n\n".join(blocks)


def designs_text() -> str:
    path = run_path("event_designs.csv")
    if not path.exists():
        return "Designs appear after the score command."
    designs = pd.read_csv(path)
    if designs.empty:
        return "No incident was scored with this run."
    blocks = []
    for row in designs.itertuples(index=False):
        hours = "no clock" if pd.isna(row.response_hours) else f"{int(row.response_hours)}h"
        blocks.append(
            f"{row.event_id} · {row.target} · {row.strategy} · {row.messenger} · {row.tone} · {hours}\n{row.response_text}"
        )
    return "\n\n".join(blocks)


def _paragraphs(style: ParagraphStyle, text: str) -> list:
    flow = []
    for block in text.split("\n"):
        line = escape(block.strip())
        if not line:
            flow.append(Spacer(1, 4))
            continue
        if block.strip().startswith("- "):
            line = "• " + line[2:]
        flow.append(Paragraph(line, style))
    return flow


def _section(styles, kicker: str, title: str, body: str) -> list:
    flow = [
        Paragraph(kicker, styles["kicker"]),
        Paragraph(title, styles["title"]),
    ]
    flow.extend(_paragraphs(styles["body"], body))
    flow.append(PageBreak())
    return flow


def _draw_page(canvas, doc) -> None:
    canvas.saveState()
    width, height = PAGE
    canvas.setFillColor(BAND)
    canvas.rect(0, height - 28, width, 28, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Times-Bold", 9)
    canvas.drawString(36, height - 18, "Riverton Clean Power  ·  Response briefing")
    canvas.setFillColor(MUTED)
    canvas.setFont("Times-Roman", 9)
    canvas.drawRightString(width - 36, 16, str(doc.page))
    canvas.restoreState()


def write_deck() -> str:
    styles = _styles()
    drivers = []
    for line in _read_text(REPORTS / "drivers.md").splitlines():
        if line.startswith("## "):
            drivers.append(line[3:])
        elif line.startswith("- ") or line.startswith("Confidence") or line.startswith("Event-level"):
            drivers.append(line)
    cluster = " ".join(_read_text(REPORTS / "cluster.md").split())[:500]
    review = " ".join(_read_text(REPORTS / "ai_review_log.md").split())[:700]
    story = []
    story.extend(
        _section(
            styles,
            "01  ·  Framing",
            "What we are deciding",
            "Riverton Clean Power needs a message and a public response for one segment, two segments, or everyone. "
            "Messages are chosen to raise expected support. Event responses are chosen to raise expected trust.\n"
            "- A is the segment itself. About half of residents.\n"
            "- A+B is 62.5% A and 37.5% B.\n"
            "- ALL is 50% A, 30% B, and 20% C.\n"
            "A segment score is the mean prediction over every labeled resident in that segment. "
            "That is the broadcast, not the historical exposed sample. Profiles are a starting point. The exposures decide the model.",
        )
    )
    story.extend(
        _section(
            styles,
            "02  ·  Data",
            "What was wrong, and what we did",
            "- 12 respondent ids were exact duplicate rows. One copy kept.\n"
            "- 40 message exposures were exact duplicate pairs. One copy kept.\n"
            "- 12 sentiment values of 9.99 and 13 support changes of -99 were set to missing.\n"
            "- Demographics are missing in places. Medians and a fixed missing level are learned inside each training fold.\n"
            "- 600 residents have no segment. They are out of the supervised fit.\n"
            "- Comments are kept as examples. They are too sparse to be the label.\n"
            "Detail is in reports/data_quality.md.",
        )
    )
    story.extend(
        _section(
            styles,
            "03  ·  Targeting",
            "Messages were not shown at random",
            "Celebrity messages are under-shown to segment B. Sign-up calls are under-shown to B and over-shown to C. "
            "Event messengers are close to balanced.\n"
            "A model fit only on people who were shown a style of message can mis-state what would happen if everyone "
            "in the segment saw it. Decision scores average the model over the full labeled roster. The observed exposed "
            "mean is reported beside it, so the gap stays visible. A clipped propensity check asks whether reweighting "
            "the exposed sample would change the practice pick. It does not replace the roster score, and it is not a causal effect.",
        )
    )
    story.extend(
        _section(
            styles,
            "04  ·  Validation",
            "Same splits for every model",
            "- Ridge, gradient-boosted trees, and a small neural net. Stacking weights are fit on an inner grouped split of the outer training data, then applied to outer-test predictions those models never saw.\n"
            "- A local instruction model predicts each segment from the profiles and the text only. Its replies are cached, then scored on the same folds. A separate profile rubric is a hand rule. Neither sees outcomes, and neither is shipped.\n"
            "- Five outer folds. Entire messages are held out together. Entire events, including every option, are held out together.\n"
            "- The comparison adds a historical segment mean, a segment-level text ridge, and a nonnegative blend. A blend ships only when its regret is strictly lower.\n"
            "- Decision metrics: Spearman, top-1, and regret. Regret chooses the model.",
        )
    )
    story.append(Paragraph("05  ·  Ship decision", styles["kicker"]))
    story.append(Paragraph("Regret, not row error", styles["title"]))
    story.append(Paragraph(ship_line(), styles["body"]))
    story.append(
        Paragraph(
            "Regret is how much worse the pick is than the true best, averaged over segments A, B, and C. Lower is better.",
            styles["fine"],
        )
    )
    rows = metric_table()
    if rows:
        table = Table(rows, colWidths=[1.3 * inch, 2.2 * inch, 1.2 * inch, 1.3 * inch, 1.1 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), BAND),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("BACKGROUND", (0, 1), (-1, -1), PAPER),
                    ("GRID", (0, 0), (-1, -1), 0.3, RULE),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(Spacer(1, 8))
        story.append(table)
    story.append(PageBreak())
    story.extend(
        _section(
            styles,
            "06  ·  Segments",
            "What moves A, B, and C",
            "Out-of-fold means from the shipped model. Practice margins use a grouped residual bootstrap. "
            "These are associations. Targeting means they are not causal effects.\n" + "\n".join(drivers[:18]),
        )
    )
    story.extend(
        _section(
            styles,
            "07  ·  Messages",
            "Picks for A, A+B, and ALL",
            picks_text() + "\nA+B can follow A because A is 62.5% of that target. ALL can reject a message C loves because C is 20%.",
        )
    )
    story.extend(
        _section(
            styles,
            "08  ·  Events",
            "A design for each target",
            designs_text(),
        )
    )
    story.extend(
        _section(
            styles,
            "09  ·  AI review",
            "Where a person checked the work",
            "- The local instruction model runs once on this machine. The metric table compares its cached replies with the trained models. The profile rubric is a separate hand rule. Neither is the scorer.\n"
            "- Response tags were reviewed. The first-pass tagger calls a bill credit deflect when the sentence also says the program is not at fault. The reviewed label is compensate.\n"
            "- Event statements are scored as the finished sentence. Facts come from the whole description.\n"
            "- A cached local-model prediction that missed the observed support is in the review log.\n"
            + review,
        )
    )
    story.extend(
        _section(
            styles,
            "10  ·  Platform",
            "From Brandwatch to a published message",
            "- Brandwatch mentions and survey files land in Cloud Storage and BigQuery.\n"
            "- Bitbucket holds this repo and runs the schema, weight, and leakage tests.\n"
            "- Training is a scheduled Cloud Run job. Forty events and a few hundred messages do not need Kubernetes.\n"
            "- The versioned artifact is loaded by a Cloud Run scoring service.\n"
            "- This package does not call a hosted model. A later production draft would still be rescored by the trained model, then approved by a person.\n"
            "- The review screen is what a later host would serve. A person approves, then the message is published.",
        )
    )
    story.extend(
        _section(
            styles,
            "11  ·  Gaps",
            "What this stack still needs",
            "- An orchestrator that can backfill a survey wave without a notebook.\n"
            "- Experiment tracking so the ship decision is a recorded comparison, not a file on one laptop.\n"
            "- Monitoring of engagement and support after send, with a drift alert when a segment's response moves.\n"
            "- A randomized next wave. The current log is targeted, so the next model will inherit that bias unless the send is an experiment.\n"
            "Those four are the missing pieces. More infrastructure would not change the decision this data can support.",
        )
    )
    story.extend(
        _section(
            styles,
            "12  ·  Limits",
            "What we would do with real outcomes",
            "- Forty events is a small content sample. Event regret is noisy.\n"
            "- Strategy and tone are inferred. Design scores move if that coding changes.\n"
            "- Practice files have no outcomes until they are graded. The evidence is the grouped cross-validation.\n"
            "- The labeled roster is the audience we would send to. A different list changes the average.\n"
            "On a real program: pre-register support change or trust change by segment, randomize the next send, and hold out a market. "
            + cluster,
        )
    )
    if story and isinstance(story[-1], PageBreak):
        story.pop()
    SLIDES.mkdir(parents=True, exist_ok=True)
    path = SLIDES / "riverton_briefing.pdf"
    document = SimpleDocTemplate(
        str(path),
        pagesize=PAGE,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.45 * inch,
        title="Riverton Clean Power response briefing",
        author="Riverton response model",
    )
    document.build(story, onFirstPage=_draw_page, onLaterPages=_draw_page)
    html_deck = SLIDES / "deck.html"
    if html_deck.exists():
        html_deck.unlink()
    return str(path)


def main() -> None:
    print(write_deck())


if __name__ == "__main__":
    main()
