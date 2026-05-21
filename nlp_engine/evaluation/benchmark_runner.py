"""benchmark_runner — standalone performance profiling.

While ``evaluation_engine`` already produces a per-run
``PerformanceProfile``, this module exists for the **dedicated**
benchmark use case:

  * run on arbitrary files (no labels needed),
  * repeat runs to measure warm-cache behaviour,
  * roughly estimate memory growth (``tracemalloc``),
  * support subsetting (single transcript, list of paths).

The ``BenchmarkResult`` is JSON-serialisable so CI can compare runs
across commits.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..disposition.decision_engine import classify_file
from ..disposition.disposition_models import FinalDispositionDecision


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptTiming:
    """Per-transcript repeated-run timing."""

    file_path: str
    disposition_code: str
    confidence: float
    runs: Tuple[float, ...]   # elapsed_ms per repeat
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Aggregate benchmark output."""

    n_files: int
    n_repeats: int
    per_transcript: Tuple[TranscriptTiming, ...]
    aggregate_mean_ms: float
    aggregate_p50_ms: float
    aggregate_p95_ms: float
    aggregate_p99_ms: float
    aggregate_min_ms: float
    aggregate_max_ms: float
    aggregate_throughput_per_sec: float
    peak_memory_kb: Optional[int]
    notes: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = max(0, min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


# ---------------------------------------------------------------------------
# Single-transcript timing
# ---------------------------------------------------------------------------


def time_transcript(
    file_path: str, *, repeats: int = 5
) -> TranscriptTiming:
    """Run ``classify_file`` repeatedly and return per-run timings.

    First run includes module-init costs (lexicon indexing etc.); the
    repeats give a warm-cache picture."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    runs: List[float] = []
    last_decision: Optional[FinalDispositionDecision] = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_decision = classify_file(file_path)
        runs.append((time.perf_counter() - t0) * 1000.0)
    assert last_decision is not None
    return TranscriptTiming(
        file_path=file_path,
        disposition_code=last_decision.disposition_code,
        confidence=last_decision.confidence,
        runs=tuple(runs),
        mean_ms=sum(runs) / len(runs),
        median_ms=_median(runs),
        min_ms=min(runs),
        max_ms=max(runs),
    )


# ---------------------------------------------------------------------------
# Batch benchmark
# ---------------------------------------------------------------------------


def run_benchmark(
    file_paths: Sequence[str],
    *,
    repeats: int = 5,
    track_memory: bool = True,
) -> BenchmarkResult:
    """Run the engine on a batch of files with repeats and stats."""
    if track_memory:
        tracemalloc.start()

    per_transcript: List[TranscriptTiming] = []
    for fp in file_paths:
        per_transcript.append(time_transcript(fp, repeats=repeats))

    peak_kb: Optional[int]
    if track_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = peak // 1024
    else:
        peak_kb = None

    # Aggregate stats use the MEAN per-transcript time (one number per
    # transcript) so the result reflects "expected per-transcript
    # cost", not the noisy cold-start outlier.
    means = [t.mean_ms for t in per_transcript]
    total_runs = [r for t in per_transcript for r in t.runs]
    aggregate_min = min(total_runs) if total_runs else 0.0
    aggregate_max = max(total_runs) if total_runs else 0.0
    aggregate_mean = sum(means) / len(means) if means else 0.0
    total_time_s = sum(total_runs) / 1000.0
    throughput = (
        len(total_runs) / total_time_s if total_time_s > 0 else 0.0
    )

    return BenchmarkResult(
        n_files=len(file_paths),
        n_repeats=repeats,
        per_transcript=tuple(per_transcript),
        aggregate_mean_ms=aggregate_mean,
        aggregate_p50_ms=_percentile(means, 50),
        aggregate_p95_ms=_percentile(means, 95),
        aggregate_p99_ms=_percentile(means, 99),
        aggregate_min_ms=aggregate_min,
        aggregate_max_ms=aggregate_max,
        aggregate_throughput_per_sec=throughput,
        peak_memory_kb=peak_kb,
        notes=(
            "Aggregate stats computed across per-transcript MEAN timings "
            "(one number per transcript). Min/Max use individual runs."
        ),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_text(report: BenchmarkResult) -> str:
    out: List[str] = []
    out.append("# Benchmark Report")
    out.append("")
    out.append(f"- **N files**: {report.n_files}")
    out.append(f"- **Repeats**: {report.n_repeats}")
    out.append(f"- **Aggregate mean (per transcript)**: {report.aggregate_mean_ms:.2f} ms")
    out.append(
        f"- **P50 / P95 / P99**: {report.aggregate_p50_ms:.2f} / "
        f"{report.aggregate_p95_ms:.2f} / {report.aggregate_p99_ms:.2f} ms"
    )
    out.append(
        f"- **Min / Max single run**: {report.aggregate_min_ms:.2f} / "
        f"{report.aggregate_max_ms:.2f} ms"
    )
    out.append(
        f"- **Throughput**: {report.aggregate_throughput_per_sec:.1f} transcripts/sec"
    )
    if report.peak_memory_kb is not None:
        out.append(f"- **Peak memory (tracemalloc)**: {report.peak_memory_kb} KB")
    out.append("")
    out.append("## Per-transcript timings")
    out.append("")
    out.append("```")
    out.append(
        f"{'FILE':40s}  {'CODE':5s}  {'CONF':5s}  "
        f"{'MEAN':6s}  {'MED':6s}  {'MIN':6s}  {'MAX':6s}"
    )
    out.append("-" * 90)
    for t in report.per_transcript:
        name = t.file_path.split("/")[-1][:40]
        out.append(
            f"{name:40s}  {t.disposition_code:5s}  {t.confidence:.2f}   "
            f"{t.mean_ms:6.2f}  {t.median_ms:6.2f}  {t.min_ms:6.2f}  {t.max_ms:6.2f}"
        )
    out.append("```")
    return "\n".join(out) + "\n"


def to_jsonable(report: BenchmarkResult) -> Dict:
    return {
        "n_files": report.n_files,
        "n_repeats": report.n_repeats,
        "aggregate": {
            "mean_ms": report.aggregate_mean_ms,
            "p50_ms": report.aggregate_p50_ms,
            "p95_ms": report.aggregate_p95_ms,
            "p99_ms": report.aggregate_p99_ms,
            "min_ms": report.aggregate_min_ms,
            "max_ms": report.aggregate_max_ms,
            "throughput_per_sec": report.aggregate_throughput_per_sec,
            "peak_memory_kb": report.peak_memory_kb,
        },
        "notes": report.notes,
        "per_transcript": [
            {
                "file_path": t.file_path,
                "disposition_code": t.disposition_code,
                "confidence": t.confidence,
                "runs": list(t.runs),
                "mean_ms": t.mean_ms,
                "median_ms": t.median_ms,
                "min_ms": t.min_ms,
                "max_ms": t.max_ms,
            }
            for t in report.per_transcript
        ],
    }
