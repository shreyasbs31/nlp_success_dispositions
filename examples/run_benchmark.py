"""run_benchmark — CLI for the standalone performance benchmark.

Usage:

    # All gold-set transcripts, 5 warm-up runs each, text report:
    python examples/run_benchmark.py

    # Provide explicit paths and dump JSON:
    python examples/run_benchmark.py path1.txt path2.txt --json bench.json

    # Custom repeat count:
    python examples/run_benchmark.py --repeats 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nlp_engine.evaluation.benchmark_runner import (  # noqa: E402
    render_text,
    run_benchmark,
    to_jsonable,
)
from nlp_engine.evaluation.gold_set import GOLD_SET  # noqa: E402


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark the NLP engine on a set of transcripts."
    )
    p.add_argument(
        "files",
        nargs="*",
        help="Transcript paths to benchmark. Defaults to the full gold set.",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Repeat runs per transcript (default: 5).",
    )
    p.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="If set, dump JSON benchmark report to PATH.",
    )
    p.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable tracemalloc memory tracking.",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    files = list(args.files)
    if not files:
        files = [g.file_path for g in GOLD_SET]

    result = run_benchmark(
        files, repeats=args.repeats, track_memory=not args.no_memory
    )

    print(render_text(result))

    if args.json:
        Path(args.json).write_text(
            json.dumps(to_jsonable(result), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n[+] JSON benchmark report written to {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
