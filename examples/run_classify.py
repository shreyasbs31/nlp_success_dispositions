"""Classify a Deepgram transcript into one of the 15 SUCCESS dispositions.

This is the main "try the engine on your own transcript" CLI.

Usage:

    # Classify every transcript in the default folder:
    python examples/run_classify.py

    # Classify a single Deepgram-format transcript file with full trace:
    python examples/run_classify.py --file /path/to/transcript.txt

    # Dump full decision JSON for every processed file:
    python examples/run_classify.py --json out_dir/

    # Override the batch directory:
    python examples/run_classify.py --dir /path/to/transcripts/

    # Show the full 15-disposition score table:
    python examples/run_classify.py --file /path/to/transcript.txt --full-scores

    # Emit production debug JSON to stdout or a file:
    python examples/run_classify.py --file /path/to/transcript.txt --debug-json -
    python examples/run_classify.py --file /path/to/transcript.txt --debug-json out.json

Input format
------------
The parser expects a Deepgram .txt export: a header block, a
``--- Speaker Transcript ---`` separator, and turns shaped like
``[00:19.000 --> 00:51.460] Speaker A conf=0.93:`` followed by indented
text. See ``drive-download-20260521T084027Z-3-001/`` for live
examples of the expected format.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nlp_engine.disposition.decision_engine import classify_file
from nlp_engine.disposition.disposition_models import FinalDispositionDecision
from nlp_engine.disposition.reporting import build_nlp_debug_report


TRANSCRIPT_DIR = os.path.join(REPO_ROOT, "drive-download-20260521T084027Z-3-001")


def _short_name(path: str) -> str:
    base = os.path.basename(path)
    return base.replace("Persistency_calling_", "")[:60]


def _print_summary(
    label: str,
    decision: FinalDispositionDecision,
    *,
    full_scores: bool = False,
) -> None:
    print("=" * 80)
    print(f"FILE: {label}")
    print(
        f"WINNER: {decision.disposition_code} "
        f"({decision.disposition_name})   "
        f"confidence={decision.confidence:.2f}"
        f"{'   [LOW CONFIDENCE]' if decision.is_low_confidence else ''}"
    )
    if decision.ambiguity_flags:
        print("AMBIGUITY:")
        for f in decision.ambiguity_flags:
            print(f"   {f.kind.value}  ->  {f.note}")
    print("TOP CANDIDATES:")
    for c in decision.top_candidates:
        marker = "*" if c.is_winner else " "
        print(
            f"   {marker} #{c.rank:02d} {c.code}  conf={c.confidence.score:.2f}  "
            f"family={c.family}  channels={list(c.supporting_channels)}"
        )
        if c.rejection_reason and not c.is_winner:
            print(f"       rejected: {c.rejection_reason}")
    if full_scores:
        print("ALL 15 SCORES:")
        for c in decision.all_scores:
            marker = "*" if c.is_winner else " "
            print(
                f"   {marker} #{c.rank:02d} {c.code}  "
                f"conf={c.confidence.score:.2f}  group={c.to_dict()['group']}"
            )


def _print_decision_detail(decision: FinalDispositionDecision) -> None:
    print()
    print("--- DECISION TRACE ---")
    for s in decision.decision_trace.steps:
        suffix = f"  events={list(s.event_ids)}" if s.event_ids else ""
        print(f"   [{s.kind}] {s.detail}{suffix}")
    print()
    print("--- WINNER CONFIDENCE BREAKDOWN ---")
    cb = decision.winner.confidence
    print(f"   base                    {cb.base:+.2f}")
    for adj in cb.adjustments:
        print(f"   {adj.delta:+.2f}    {adj.reason}")
    print("   ----")
    print(f"   final                   {cb.score:.2f}")
    print()
    print("--- WINNER REASONING ---")
    for r in decision.winner.reasoning:
        print(f"   {r}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--file",
        help="Process a single Deepgram-format transcript with full trace.",
    )
    parser.add_argument(
        "--json",
        metavar="DIR",
        help="Output directory; write the full decision JSON per transcript.",
    )
    parser.add_argument(
        "--debug-json",
        metavar="PATH_OR_STDOUT",
        help=(
            "Write production NLP debug JSON for one transcript. "
            "Use '-' for stdout or provide an output file path."
        ),
    )
    parser.add_argument(
        "--dir",
        default=TRANSCRIPT_DIR,
        help=f"Transcript directory for batch mode (default: {TRANSCRIPT_DIR}).",
    )
    parser.add_argument(
        "--full-scores",
        action="store_true",
        help="Print the full 15-disposition score table.",
    )
    args = parser.parse_args()

    if args.debug_json and not args.file:
        parser.error("--debug-json requires --file")
    if args.debug_json == "-" and args.json:
        parser.error("--debug-json - cannot be combined with --json")

    out_dir = args.json
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.file:
        paths = [args.file]
    else:
        paths = sorted(glob.glob(os.path.join(args.dir, "*.txt")))
        if not paths:
            print(f"no .txt files in {args.dir!r}", file=sys.stderr)
            return 1

    for path in paths:
        decision = classify_file(path)
        if not (args.debug_json == "-"):
            _print_summary(_short_name(path), decision, full_scores=args.full_scores)
            if args.file:
                _print_decision_detail(decision)
        if out_dir:
            out_name = os.path.basename(path).replace(".txt", ".decision.json")
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fp:
                json.dump(decision.to_dict(), fp, indent=2, ensure_ascii=False)
            print(f"  -> wrote {out_name}")
        if args.debug_json:
            report = build_nlp_debug_report(path)
            if args.debug_json == "-":
                json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
                print()
            else:
                with open(args.debug_json, "w", encoding="utf-8") as fp:
                    json.dump(report, fp, indent=2, ensure_ascii=False)
                print(f"  -> wrote debug JSON to {args.debug_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
