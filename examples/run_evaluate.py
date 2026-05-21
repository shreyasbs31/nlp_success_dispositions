"""run_evaluate — CLI for the Phase 5 evaluation harness.

Usage:

    python examples/run_evaluate.py                   # text report to stdout
    python examples/run_evaluate.py --json out.json   # also dump JSON
    python examples/run_evaluate.py --snapshot regression_baseline.json
        # snapshot decisions for regression diffing

    python examples/run_evaluate.py --regression regression_baseline.json
        # compare current run to a baseline

All numbers ultimately come from ``evaluation_engine.run_evaluation``
on the curated gold set in ``nlp_engine/evaluation/gold_set.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repository root is on sys.path so this script is runnable
# directly from the workspace.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nlp_engine.evaluation.evaluation_engine import run_evaluation  # noqa: E402
from nlp_engine.evaluation.evaluation_reports import (  # noqa: E402
    render_json_report,
    render_text_report,
)
from nlp_engine.evaluation.regression_runner import (  # noqa: E402
    baseline_to_jsonable,
    diff_baselines,
    read_baseline,
    snapshot,
    write_baseline,
)


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the Phase 5 evaluation harness on the gold set."
    )
    p.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="If set, also write the full JSON report to PATH.",
    )
    p.add_argument(
        "--snapshot",
        metavar="PATH",
        default=None,
        help="Write a regression baseline to PATH (JSON).",
    )
    p.add_argument(
        "--regression",
        metavar="PATH",
        default=None,
        help="Compare the current run to the baseline at PATH and print a diff.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the text report on stdout.",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    result = run_evaluation()

    if not args.quiet:
        print(render_text_report(result))

    if args.json:
        Path(args.json).write_text(render_json_report(result), encoding="utf-8")
        print(f"\n[+] JSON report written to {args.json}")

    decisions_pairs = [(r.transcript_id, r.decision) for r in result.records]

    if args.snapshot:
        baseline = snapshot(
            decisions_pairs,
            metadata={
                "n_transcripts": str(len(result.records)),
                "engine_version": "0.5.0",
            },
        )
        write_baseline(baseline, args.snapshot)
        print(f"\n[+] Regression baseline written to {args.snapshot}")

    if args.regression:
        baseline = read_baseline(args.regression)
        current = snapshot(decisions_pairs)
        diff = diff_baselines(baseline, current)
        print("\n## Regression diff vs " + args.regression)
        print(
            f"\n- Disposition changes : {diff.n_disposition_changes}"
            f"\n- Confidence drifts   : {diff.n_confidence_drifts} "
            f"(threshold ±{diff.drift_threshold:.2f})"
            f"\n- Flag-set changes    : {diff.n_flag_changes}"
            f"\n- New transcripts     : {diff.n_new_transcripts}"
            f"\n- Missing transcripts : {diff.n_missing_transcripts}"
        )
        if diff.n_disposition_changes or diff.n_confidence_drifts or diff.n_flag_changes:
            print("\nPer-transcript diffs:")
            for d in diff.diffs:
                if (
                    d.disposition_changed
                    or (
                        d.confidence_delta is not None
                        and abs(d.confidence_delta) >= diff.drift_threshold
                    )
                    or d.flags_added
                    or d.flags_removed
                ):
                    delta = (
                        f"{d.confidence_delta:+.2f}"
                        if d.confidence_delta is not None
                        else "—"
                    )
                    print(
                        f"  - {d.transcript_id}: "
                        f"{d.baseline_code or '—'} → {d.current_code or '—'}, "
                        f"Δconf={delta}, "
                        f"+flags={list(d.flags_added)} -flags={list(d.flags_removed)}"
                    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
