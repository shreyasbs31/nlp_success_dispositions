"""Example runner: normalise every .txt transcript in the labelled folder.

Two modes:

    python examples/run_normalize.py
        Print a compact human-readable summary for each transcript.

    python examples/run_normalize.py --json out_dir/
        Write one JSON file per transcript into ``out_dir/``.

    python examples/run_normalize.py --file <path>
        Process a single transcript and dump full canonical view.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import List

# Allow running this file directly without installing the package.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nlp_engine.preprocessing.normalize import NormalizedTranscript, normalize_file, to_json
from nlp_engine.preprocessing.speaker_role import SpeakerRole


TRANSCRIPT_DIR = os.path.join(
    REPO_ROOT, "drive-download-20260521T084027Z-3-001"
)


def _short_name(path: str) -> str:
    return os.path.basename(path).replace("Persistency_calling_", "")[:60]


def _print_summary(nt: NormalizedTranscript) -> None:
    short = _short_name(nt.source_file)
    print("=" * 80)
    print(f"FILE: {short}")
    print(f"DURATION: {nt.metadata.duration}   ASR_CONF: {nt.metadata.asr_confidence}")
    print(f"TURNS: {len(nt.turns)}   ROLES:", end="")
    for lbl, role in nt.role_assignments.items():
        marker = " " if role.role != SpeakerRole.AGENT else " * "
        print(f"{marker}{lbl}={role.role.value} (conf={role.confidence:.2f})", end="")
    print()
    print("CUSTOMER CATEGORY SUMMARY:")
    for category, count in sorted(
        nt.customer_category_summary().items(), key=lambda kv: -kv[1]
    ):
        print(f"   {count:>3d}  {category}")


def _print_turn_detail(nt: NormalizedTranscript, max_chars: int = 200) -> None:
    print()
    print("--- TURNS ---")
    for t in nt.turns:
        marker = "AGT" if t.speaker_role == SpeakerRole.AGENT else "CUS"
        tag = f"[{t.start_time:6.1f}-{t.end_time:6.1f}] {marker} {t.speaker_label}"
        print(f"\n{tag}")
        body = t.cleaned_text or "(boilerplate-only turn)"
        if len(body) > max_chars:
            body = body[:max_chars] + " ..."
        print(f"   {body}")
        if t.canonical_tokens:
            cans = "  ".join(
                f"[{tok.canonical}]={tok.surface!r}" for tok in t.canonical_tokens
            )
            print(f"   tokens: {cans}")
        if t.removed_spans:
            reasons = ", ".join(sorted({s.reason for s in t.removed_spans}))
            print(f"   removed: {reasons}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        help="process a single transcript and print full per-turn detail",
    )
    parser.add_argument(
        "--json",
        help="output directory; write one JSON file per transcript",
    )
    parser.add_argument(
        "--dir",
        default=TRANSCRIPT_DIR,
        help=f"transcript directory (default: {TRANSCRIPT_DIR})",
    )
    args = parser.parse_args()

    if args.file:
        paths = [args.file]
    else:
        paths = sorted(glob.glob(os.path.join(args.dir, "*.txt")))
        if not paths:
            print(f"no .txt files in {args.dir!r}", file=sys.stderr)
            return 1

    out_dir = args.json
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for path in paths:
        nt = normalize_file(path)
        _print_summary(nt)
        if args.file:
            _print_turn_detail(nt)
        if out_dir:
            out_name = os.path.basename(path).replace(".txt", ".normalized.json")
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fp:
                fp.write(to_json(nt))
            print(f"  -> wrote {out_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
