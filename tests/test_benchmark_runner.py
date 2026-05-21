"""Tests for nlp_engine.benchmark_runner."""

from __future__ import annotations

import json

import pytest

from nlp_engine.evaluation.benchmark_runner import (
    render_text,
    run_benchmark,
    time_transcript,
    to_jsonable,
)
from nlp_engine.evaluation.gold_set import GOLD_SET


def test_time_transcript_single_file() -> None:
    path = GOLD_SET[0].file_path
    timing = time_transcript(path, repeats=2)
    assert timing.file_path == path
    assert len(timing.runs) == 2
    assert all(r > 0 for r in timing.runs)
    assert timing.min_ms <= timing.median_ms <= timing.max_ms
    assert timing.disposition_code   # non-empty


def test_time_transcript_zero_repeats_raises() -> None:
    with pytest.raises(ValueError):
        time_transcript(GOLD_SET[0].file_path, repeats=0)


def test_run_benchmark_aggregates() -> None:
    files = [g.file_path for g in GOLD_SET[:3]]
    report = run_benchmark(files, repeats=2, track_memory=False)
    assert report.n_files == 3
    assert report.n_repeats == 2
    assert len(report.per_transcript) == 3
    assert report.aggregate_mean_ms > 0
    assert report.aggregate_throughput_per_sec > 0


def test_run_benchmark_with_memory_tracking() -> None:
    files = [GOLD_SET[0].file_path]
    report = run_benchmark(files, repeats=1, track_memory=True)
    assert report.peak_memory_kb is not None
    assert report.peak_memory_kb >= 0


def test_render_text_includes_summary_and_table() -> None:
    files = [g.file_path for g in GOLD_SET[:2]]
    report = run_benchmark(files, repeats=1, track_memory=False)
    text = render_text(report)
    assert "Benchmark Report" in text
    assert "Per-transcript timings" in text


def test_to_jsonable_is_valid_json() -> None:
    files = [GOLD_SET[0].file_path]
    report = run_benchmark(files, repeats=1, track_memory=False)
    payload = to_jsonable(report)
    serialised = json.dumps(payload)
    assert json.loads(serialised)["n_files"] == 1
