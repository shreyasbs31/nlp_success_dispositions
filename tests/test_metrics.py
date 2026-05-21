"""Tests for nlp_engine.metrics."""

from __future__ import annotations

import pytest

from nlp_engine.evaluation.metrics import (
    accuracy,
    confidence_correctness,
    confusion_pairs,
    global_metrics,
    per_class_metrics,
    ranking_metrics,
    top_k_accuracy,
)


CODES = ("0013", "0024", "0025", "0017")


# ---------------------------------------------------------------------------
# Sanity / shape
# ---------------------------------------------------------------------------


def test_accuracy_perfect() -> None:
    assert accuracy(["0013", "0024"], ["0013", "0024"]) == 1.0


def test_accuracy_zero() -> None:
    assert accuracy(["0013", "0024"], ["0024", "0013"]) == 0.0


def test_accuracy_partial() -> None:
    assert accuracy(["0013", "0024", "0025"], ["0013", "0017", "0025"]) == pytest.approx(2 / 3)


def test_accuracy_drops_disputed() -> None:
    """Entries with y_true=None must be excluded from accuracy."""
    acc = accuracy([None, "0013", "0024"], ["0017", "0013", "0024"])
    assert acc == 1.0   # 2/2 after dropping the disputed


def test_accuracy_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        accuracy(["0013"], ["0013", "0024"])


def test_predicted_none_raises() -> None:
    with pytest.raises(ValueError):
        accuracy(["0013"], [None])


# ---------------------------------------------------------------------------
# Per-class metrics
# ---------------------------------------------------------------------------


def test_per_class_basic() -> None:
    """Two correct, one swap."""
    y_true = ["0013", "0013", "0024"]
    y_pred = ["0013", "0024", "0024"]
    metrics = {m.code: m for m in per_class_metrics(y_true, y_pred, CODES)}

    # 0013: TP=1, FP=0, FN=1 → P=1.0, R=0.5, F1=0.667
    assert metrics["0013"].precision == 1.0
    assert metrics["0013"].recall == 0.5
    assert metrics["0013"].f1 == pytest.approx(2 / 3)
    assert metrics["0013"].support == 2

    # 0024: TP=1, FP=1, FN=0 → P=0.5, R=1.0, F1=0.667
    assert metrics["0024"].precision == 0.5
    assert metrics["0024"].recall == 1.0
    assert metrics["0024"].f1 == pytest.approx(2 / 3)
    assert metrics["0024"].support == 1


def test_per_class_skips_completely_absent_codes() -> None:
    pcs = per_class_metrics(["0013"], ["0013"], CODES)
    codes_present = {m.code for m in pcs}
    assert codes_present == {"0013"}


def test_global_metrics_matches_per_class_macro() -> None:
    y_true = ["0013", "0024", "0025"]
    y_pred = ["0013", "0024", "0017"]
    g = global_metrics(y_true, y_pred, CODES)
    # 2/3 correct
    assert g.accuracy == pytest.approx(2 / 3)
    assert g.n_samples == 3
    assert g.n_correct == 2


# ---------------------------------------------------------------------------
# Confusion pairs
# ---------------------------------------------------------------------------


def test_confusion_pairs_counts() -> None:
    y_true = ["0013", "0013", "0024", "0024", "0025"]
    y_pred = ["0013", "0024", "0024", "0013", "0025"]
    pairs = confusion_pairs(y_true, y_pred)
    assert pairs[("0013", "0013")] == 1
    assert pairs[("0013", "0024")] == 1
    assert pairs[("0024", "0024")] == 1
    assert pairs[("0024", "0013")] == 1
    assert pairs[("0025", "0025")] == 1
    assert sum(pairs.values()) == 5


# ---------------------------------------------------------------------------
# Top-K ranking
# ---------------------------------------------------------------------------


def test_top_k_accuracy_top1_matches_accuracy() -> None:
    y_true = ["0013", "0024"]
    y_ranked = [["0013", "0017"], ["0024", "0013"]]
    assert top_k_accuracy(y_true, y_ranked, 1) == 1.0


def test_top_k_accuracy_top2_picks_up_runner_up() -> None:
    y_true = ["0013", "0024"]
    y_ranked = [["0017", "0013"], ["0024", "0013"]]
    assert top_k_accuracy(y_true, y_ranked, 1) == 0.5
    assert top_k_accuracy(y_true, y_ranked, 2) == 1.0


def test_top_k_accuracy_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        top_k_accuracy(["0013"], [["0013"]], 0)


def test_ranking_metrics_bundle() -> None:
    y_true = ["0013", "0024", "0025"]
    y_ranked = [["0013"], ["0024", "0013"], ["0017", "0025"]]
    rm = ranking_metrics(y_true, y_ranked)
    assert rm.top_1 == pytest.approx(2 / 3)
    assert rm.top_2 == 1.0
    assert rm.top_3 == 1.0
    assert rm.n_samples == 3


# ---------------------------------------------------------------------------
# Confidence vs correctness
# ---------------------------------------------------------------------------


def test_confidence_correctness_splits_groups() -> None:
    y_true = ["0013", "0024", "0024"]
    y_pred = ["0013", "0017", "0024"]
    confs = [0.9, 0.5, 0.8]
    cc = confidence_correctness(y_true, y_pred, confs)
    assert cc.n_correct == 2          # 0013 + 0024
    assert cc.n_incorrect == 1        # 0024→0017
    assert cc.mean_confidence_correct == pytest.approx((0.9 + 0.8) / 2)
    assert cc.mean_confidence_incorrect == pytest.approx(0.5)


def test_confidence_correctness_zero_incorrect() -> None:
    """Degenerate but valid: no incorrect predictions."""
    cc = confidence_correctness(["0013"], ["0013"], [0.9])
    assert cc.n_incorrect == 0
    assert cc.mean_confidence_incorrect == 0.0
    assert cc.n_correct == 1
