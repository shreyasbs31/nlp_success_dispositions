"""Integration tests — full Phase 5 evaluation on the 7-transcript gold set.

These tests exercise the orchestrator and verify that the framework
produces sensible numbers on real data. They are intentionally
robust to small confidence shifts (use ranges, not exact equality)
since lexicon expansion is expected to nudge confidences over time.
"""

from __future__ import annotations

import json

import pytest

from nlp_engine.evaluation.evaluation_engine import (
    AgreementKind,
    filter_records_by_agreement,
    filter_records_by_disposition,
    filter_records_by_flag,
    run_evaluation,
)
from nlp_engine.evaluation.evaluation_reports import (
    render_json_report,
    render_text_report,
    result_to_jsonable,
)
from nlp_engine.evaluation.gold_set import GOLD_SET, gold_corrected_only


# Module-scoped fixture so we pay the pipeline cost once per test
# session instead of once per test.


@pytest.fixture(scope="module")
def result():
    return run_evaluation()


# ---------------------------------------------------------------------------
# Shape & coverage
# ---------------------------------------------------------------------------


def test_all_gold_transcripts_get_a_record(result) -> None:
    assert len(result.records) == len(GOLD_SET)
    gold_ids = {g.transcript_id for g in GOLD_SET}
    record_ids = {r.transcript_id for r in result.records}
    assert gold_ids == record_ids


def test_every_record_has_decision_and_timing(result) -> None:
    for r in result.records:
        assert r.decision is not None
        assert r.elapsed_ms > 0.0
        assert 0.0 <= r.confidence <= 1.0
        assert r.ranked_candidates, "candidates must not be empty"


def test_records_carry_two_labels(result) -> None:
    for r in result.records:
        assert isinstance(r.original_label, str)
        # corrected_label may be None for disputed entries.
        assert r.corrected_label is None or isinstance(r.corrected_label, str)


# ---------------------------------------------------------------------------
# Accuracy expectations on the curated 6
# ---------------------------------------------------------------------------


def test_accuracy_vs_corrected_is_perfect_on_curated_subset(result) -> None:
    """With the F21785B disputed entry excluded, the engine should
    classify the remaining 6 correctly against the curated labels."""
    assert result.metrics_vs_corrected.accuracy == pytest.approx(1.0)
    assert result.metrics_vs_corrected.n_samples == len(gold_corrected_only())


def test_accuracy_vs_original_lower_than_corrected(result) -> None:
    """Filename labels are noisier — the gap proves it."""
    assert (
        result.metrics_vs_corrected.accuracy
        > result.metrics_vs_original.accuracy
    )


def test_label_noise_count_matches_curated_disagreements(result) -> None:
    """F21589 and F21731C both have engine matching corrected and
    disagreeing with the filename."""
    assert result.n_label_noise == 2
    assert result.n_disputed == 1   # F21785B
    assert result.n_true_errors == 0


# ---------------------------------------------------------------------------
# Per-class
# ---------------------------------------------------------------------------


def test_per_class_metrics_have_one_row_per_label_present(result) -> None:
    # The curated gold set covers 6 distinct dispositions.
    codes = {m.code for m in result.per_class_vs_corrected}
    assert codes == {"0013", "0021", "0022", "0023", "0025", "0029"}


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_top1_equals_accuracy(result) -> None:
    assert result.ranking_vs_corrected.top_1 == pytest.approx(
        result.metrics_vs_corrected.accuracy
    )
    assert result.ranking_vs_corrected.top_2 >= result.ranking_vs_corrected.top_1
    assert result.ranking_vs_corrected.top_3 >= result.ranking_vs_corrected.top_2


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def test_calibration_report_is_built(result) -> None:
    cal = result.calibration_vs_corrected
    assert cal.n_samples == 6
    assert 0.0 <= cal.ece <= 1.0
    assert 0.0 <= cal.mce <= 1.0
    assert len(cal.bins) == 10


# ---------------------------------------------------------------------------
# Ambiguity
# ---------------------------------------------------------------------------


def test_passive_commitment_flagged_on_F21785O(result) -> None:
    """F21785O is the canonical passive-online-commitment case."""
    rec = next(r for r in result.records if r.transcript_id == "F21785O")
    assert "passive_commitment_only" in rec.ambiguity_flag_kinds


def test_channel_switch_flagged_on_F21422(result) -> None:
    rec = next(r for r in result.records if r.transcript_id == "F21422")
    assert "channel_switch_detected" in rec.ambiguity_flag_kinds


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------


def test_failure_clusters_include_label_noise(result) -> None:
    cluster_cats = {cl.category.value for cl in result.failure_report.clusters}
    assert "LABEL_NOISE" in cluster_cats


def test_label_noise_failures_match_curated_set(result) -> None:
    label_noise_ids = {
        c.transcript_id
        for c in result.failure_report.cases
        if c.category.value == "LABEL_NOISE"
    }
    assert label_noise_ids == {"F21589", "F21731C"}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_routing_distribution_is_sensible(result) -> None:
    s = result.routing_summary
    assert s.n_total == 7
    # The passive-online F21785O has very low conf (0.40) and should be
    # REJECT or REVIEW.
    rec = next(v for v in s.verdicts if v.transcript_id == "F21785O")
    assert rec.recommendation.value in {"REJECT", "REVIEW"}


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


def test_performance_meets_starter_threshold(result) -> None:
    p = result.performance
    assert p.n_transcripts == 7
    # Plenty of slack — the engine is genuinely fast.
    assert p.p95_elapsed_ms < 100.0
    assert p.transcripts_per_second > 10.0


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_text_report_renders(result) -> None:
    text = render_text_report(result)
    assert "Phase 5 Evaluation Report" in text
    assert "Confidence calibration" in text
    assert "Human-review routing" in text


def test_json_report_is_valid_json(result) -> None:
    js = render_json_report(result)
    payload = json.loads(js)
    assert "summary" in payload
    assert "records" in payload
    assert payload["summary"]["n_transcripts"] == 7


def test_result_to_jsonable_round_trip(result) -> None:
    payload = result_to_jsonable(result)
    serialised = json.dumps(payload)
    parsed = json.loads(serialised)
    assert parsed["summary"]["n_transcripts"] == 7


# ---------------------------------------------------------------------------
# Subset filters
# ---------------------------------------------------------------------------


def test_filter_records_by_disposition(result) -> None:
    bank_subset = filter_records_by_disposition(result.records, "0013")
    assert len(bank_subset) == 1
    assert bank_subset[0].transcript_id == "F21589"


def test_filter_records_by_agreement(result) -> None:
    label_noise = filter_records_by_agreement(
        result.records, AgreementKind.LABEL_NOISE
    )
    ids = {r.transcript_id for r in label_noise}
    assert ids == {"F21589", "F21731C"}


def test_filter_records_by_flag(result) -> None:
    passive = filter_records_by_flag(result.records, "passive_commitment_only")
    assert len(passive) == 1
    assert passive[0].transcript_id == "F21785O"
