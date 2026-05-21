"""Tests for nlp_engine.calibration."""

from __future__ import annotations

import pytest

from nlp_engine.evaluation.calibration import (
    build_calibration_report,
    build_reliability_bins,
    confidence_histogram,
    expected_calibration_error,
    maximum_calibration_error,
)


# ---------------------------------------------------------------------------
# Bin construction
# ---------------------------------------------------------------------------


def test_perfect_calibration_zero_ece() -> None:
    """If every bin's accuracy matches its mean confidence exactly,
    ECE should be 0."""
    correctness = [True, True, True, False, True]
    confs = [0.6, 0.6, 0.6, 0.6, 1.0]   # bin 6 has 0.8 acc + 0.6 mean conf → gap = 0.2
    # The above isn't perfectly calibrated; build something simpler.
    correctness = [True] * 8 + [False] * 2
    confs = [0.8] * 10
    bins = build_reliability_bins(correctness, confs, n_bins=10)
    # All in bin index 8: accuracy 0.8, mean_confidence 0.8, gap 0.
    bin8 = next(b for b in bins if 0.7 <= b.lower < 0.9 and b.n > 0)
    assert bin8.n == 10
    assert bin8.accuracy == pytest.approx(0.8)
    assert bin8.mean_confidence == pytest.approx(0.8)
    assert bin8.gap == pytest.approx(0.0)
    assert expected_calibration_error(bins) == pytest.approx(0.0)
    assert maximum_calibration_error(bins) == pytest.approx(0.0)


def test_overconfident_detected() -> None:
    """Confidence 0.9 but only 50% correct → negative gap, ECE > 0."""
    correctness = [True, False] * 5    # 50% accuracy
    confs = [0.9] * 10
    bins = build_reliability_bins(correctness, confs, n_bins=10)
    populated = [b for b in bins if b.n > 0]
    assert len(populated) == 1
    b = populated[0]
    assert b.accuracy == pytest.approx(0.5)
    assert b.mean_confidence == pytest.approx(0.9)
    assert b.gap == pytest.approx(-0.4)
    assert expected_calibration_error(bins) == pytest.approx(0.4)
    assert maximum_calibration_error(bins) == pytest.approx(0.4)


def test_underconfident_detected() -> None:
    """Confidence 0.4 but 100% correct → positive gap."""
    correctness = [True] * 10
    confs = [0.4] * 10
    bins = build_reliability_bins(correctness, confs, n_bins=10)
    populated = [b for b in bins if b.n > 0]
    b = populated[0]
    assert b.gap == pytest.approx(0.6)


def test_confidence_1_0_goes_in_last_bin() -> None:
    bins = build_reliability_bins([True], [1.0], n_bins=10)
    last = bins[-1]
    assert last.n == 1


def test_invalid_confidence_raises() -> None:
    with pytest.raises(ValueError):
        build_reliability_bins([True], [1.5], n_bins=10)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        build_reliability_bins([True], [0.5, 0.6], n_bins=10)


def test_invalid_n_bins_raises() -> None:
    with pytest.raises(ValueError):
        build_reliability_bins([True], [0.5], n_bins=0)


# ---------------------------------------------------------------------------
# Aggregate ECE / MCE
# ---------------------------------------------------------------------------


def test_empty_bins_ece_zero() -> None:
    bins = build_reliability_bins([], [], n_bins=10)
    assert expected_calibration_error(bins) == 0.0
    assert maximum_calibration_error(bins) == 0.0


def test_ece_weighted_by_support() -> None:
    """ECE should weight by support count."""
    correctness = [True, True, True, False] + [True] * 100
    confs = [0.9, 0.9, 0.9, 0.9] + [0.5] * 100
    bins = build_reliability_bins(correctness, confs, n_bins=10)
    ece = expected_calibration_error(bins)
    # Bin 9 (conf 0.9): 3/4 = 0.75 acc, mean 0.9, gap -0.15
    # Bin 5 (conf 0.5): 100/100 = 1.0 acc, mean 0.5, gap +0.5
    # Weighted ECE = (4 * 0.15 + 100 * 0.5) / 104 ≈ 0.486
    assert ece == pytest.approx((4 * 0.15 + 100 * 0.5) / 104, rel=1e-3)


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------


def test_build_calibration_report_filters_disputed() -> None:
    y_true = [None, "0013", "0024"]
    y_pred = ["0017", "0013", "0024"]
    confs = [0.4, 0.9, 0.9]
    rep = build_calibration_report(y_true, y_pred, confs, n_bins=10)
    assert rep.n_samples == 2   # disputed dropped
    assert rep.ece >= 0.0


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_confidence_histogram_buckets() -> None:
    hist = confidence_histogram([0.1, 0.15, 0.5, 0.95], n_bins=10)
    assert hist[1].n == 2   # 0.1 and 0.15 go in [0.1, 0.2)
    assert hist[5].n == 1   # 0.5 goes in [0.5, 0.6)
    assert hist[9].n == 1   # 0.95 in [0.9, 1.0]
