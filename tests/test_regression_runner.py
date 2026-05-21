"""Tests for nlp_engine.regression_runner."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from nlp_engine.disposition.disposition_models import (
    AmbiguityFlag,
    AmbiguityKind,
    ConfidenceBreakdown,
    DecisionTrace,
    DispositionCandidate,
    FinalDispositionDecision,
    family_for_code,
)
from nlp_engine.evaluation.regression_runner import (
    BaselineEntry,
    baseline_from_jsonable,
    baseline_to_jsonable,
    diff_baselines,
    read_baseline,
    snapshot,
    write_baseline,
)


def _decision(
    *,
    code: str = "0024",
    confidence: float = 0.85,
    flags: tuple = (),
    candidates: tuple = ("0024", "0017"),
) -> FinalDispositionDecision:
    cand_objs = []
    for code_i in candidates:
        cand_objs.append(
            DispositionCandidate(
                code=code_i,
                name=code_i,
                family=family_for_code(code_i),
                supporting_event_ids=(),
                supporting_channels=(),
                rule_notes="test",
                reasoning=("test",),
                confidence=ConfidenceBreakdown(
                    base=confidence, adjustments=(), score=confidence
                ),
                is_winner=code_i == code,
            )
        )
    flag_objs = tuple(AmbiguityFlag(kind=k, note=k.value) for k in flags)
    return FinalDispositionDecision(
        disposition_code=code,
        disposition_name=code,
        confidence=confidence,
        candidates=tuple(cand_objs),
        decision_trace=DecisionTrace(steps=()),
        ambiguity_flags=flag_objs,
        winner=cand_objs[0],
    )


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def test_snapshot_captures_disposition_confidence_flags_candidates() -> None:
    b = snapshot(
        [
            ("T1", _decision(code="0013", confidence=0.92, flags=(AmbiguityKind.CHANNEL_SWITCH_DETECTED,))),
        ]
    )
    assert len(b.entries) == 1
    e = b.entries[0]
    assert e.transcript_id == "T1"
    assert e.disposition_code == "0013"
    assert e.confidence == pytest.approx(0.92)
    assert "channel_switch_detected" in e.ambiguity_flags


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def test_baseline_json_round_trip() -> None:
    b = snapshot([("T1", _decision())], metadata={"engine_version": "0.5.0"})
    payload = baseline_to_jsonable(b)
    b2 = baseline_from_jsonable(payload)
    assert b2.entries == b.entries
    assert b2.metadata.get("engine_version") == "0.5.0"


def test_write_and_read_baseline(tmp_path: Path) -> None:
    b = snapshot([("T1", _decision(code="0013"))])
    p = tmp_path / "baseline.json"
    write_baseline(b, str(p))
    b2 = read_baseline(str(p))
    assert b2.entries == b.entries


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


def test_diff_no_change() -> None:
    decisions = [("T1", _decision(code="0013", confidence=0.9))]
    base = snapshot(decisions)
    cur = snapshot(decisions)
    diff = diff_baselines(base, cur)
    assert diff.n_disposition_changes == 0
    assert diff.n_confidence_drifts == 0
    assert diff.n_flag_changes == 0


def test_diff_disposition_changed() -> None:
    base = snapshot([("T1", _decision(code="0013"))])
    cur = snapshot([("T1", _decision(code="0024"))])
    diff = diff_baselines(base, cur)
    assert diff.n_disposition_changes == 1
    td = diff.diffs[0]
    assert td.baseline_code == "0013"
    assert td.current_code == "0024"
    assert td.disposition_changed


def test_diff_confidence_drift_threshold() -> None:
    base = snapshot([("T1", _decision(confidence=0.80))])
    cur = snapshot([("T1", _decision(confidence=0.84))])
    diff_small = diff_baselines(base, cur, drift_threshold=0.05)
    assert diff_small.n_confidence_drifts == 0   # |delta|=0.04 below threshold

    cur = snapshot([("T1", _decision(confidence=0.86))])
    diff_big = diff_baselines(base, cur, drift_threshold=0.05)
    assert diff_big.n_confidence_drifts == 1


def test_diff_new_and_missing_transcripts() -> None:
    base = snapshot([("T1", _decision())])
    cur = snapshot([("T2", _decision())])
    diff = diff_baselines(base, cur)
    assert diff.n_new_transcripts == 1
    assert diff.n_missing_transcripts == 1


def test_diff_flag_added_and_removed() -> None:
    base = snapshot([("T1", _decision(flags=(AmbiguityKind.CHANNEL_SWITCH_DETECTED,)))])
    cur = snapshot([("T1", _decision(flags=(AmbiguityKind.UNRESOLVED_CHANNEL,)))])
    diff = diff_baselines(base, cur)
    assert diff.n_flag_changes == 1
    td = diff.diffs[0]
    assert "channel_switch_detected" in td.flags_removed
    assert "unresolved_channel" in td.flags_added
