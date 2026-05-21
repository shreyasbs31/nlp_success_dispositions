"""Tests for nlp_engine.confusion_analysis."""

from __future__ import annotations

import pytest

from nlp_engine.evaluation.confusion_analysis import (
    build_confusion_report,
    known_collision_pairs,
    matrix_grid,
)


def test_empty_input_returns_empty_report() -> None:
    rep = build_confusion_report([], [], [])
    assert rep.cells == ()
    assert rep.top_pairs == ()
    assert rep.labels == ()


def test_perfect_classification_gives_no_top_pairs() -> None:
    rep = build_confusion_report(
        ["0013", "0024"], ["0013", "0024"], ["T1", "T2"]
    )
    assert len(rep.cells) == 2
    assert all(c.is_correct for c in rep.cells)
    assert rep.top_pairs == ()
    assert rep.labels == ("0013", "0024")


def test_off_diagonal_pair_surfaces() -> None:
    """0024 mis-predicted as 0013 should surface as the top pair."""
    rep = build_confusion_report(
        ["0024", "0024", "0024"], ["0013", "0013", "0024"], ["A", "B", "C"]
    )
    assert len(rep.top_pairs) == 1
    p = rep.top_pairs[0]
    assert (p.true_label, p.predicted_label) == ("0024", "0013")
    assert p.count == 2
    assert sorted(p.transcript_ids) == ["A", "B"]


def test_expected_pair_carries_root_cause_hint() -> None:
    """0014 ↔ 0025 is in the expected-collision catalogue."""
    rep = build_confusion_report(
        ["0014"], ["0025"], ["T1"]
    )
    assert len(rep.top_pairs) == 1
    p = rep.top_pairs[0]
    assert p.expected is True
    assert p.root_cause_hint is not None
    assert "tense" in p.root_cause_hint.lower()


def test_unknown_pair_no_hint() -> None:
    rep = build_confusion_report(
        ["0012"], ["0017"], ["T1"]
    )
    assert len(rep.top_pairs) == 1
    p = rep.top_pairs[0]
    assert p.expected is False
    assert p.root_cause_hint is None


def test_disputed_label_excluded() -> None:
    """y_true=None entries don't count."""
    rep = build_confusion_report(
        [None, "0013"], ["0024", "0013"], ["T1", "T2"]
    )
    assert sum(c.count for c in rep.cells) == 1


def test_predicted_none_raises() -> None:
    with pytest.raises(ValueError):
        build_confusion_report(["0013"], [None], ["T1"])


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        build_confusion_report(["0013"], ["0013", "0024"], ["T1", "T2"])


def test_top_n_cap_respected() -> None:
    y_true = ["0013"] * 5 + ["0024"] * 5
    y_pred = ["0024"] * 5 + ["0013"] * 5
    rep = build_confusion_report(
        y_true, y_pred, [f"T{i}" for i in range(10)], top_n=1
    )
    assert len(rep.top_pairs) == 1


# ---------------------------------------------------------------------------
# Matrix grid
# ---------------------------------------------------------------------------


def test_matrix_grid_shape() -> None:
    rep = build_confusion_report(
        ["0013", "0024", "0024"], ["0013", "0024", "0013"], ["A", "B", "C"]
    )
    labels, matrix = matrix_grid(rep)
    assert labels == ("0013", "0024")
    assert matrix[0][0] == 1   # 0013 → 0013
    assert matrix[1][1] == 1   # 0024 → 0024
    assert matrix[1][0] == 1   # 0024 → 0013
    assert matrix[0][1] == 0


# ---------------------------------------------------------------------------
# Expected pairs catalogue
# ---------------------------------------------------------------------------


def test_known_collision_pairs_contains_expected_pairs() -> None:
    pairs = known_collision_pairs()
    pair_sets = {(a, b) for a, b, _ in pairs}
    assert ("0013", "0024") in pair_sets
    assert ("0014", "0025") in pair_sets
    assert ("0011", "0016") in pair_sets
    assert ("0021", "0023") in pair_sets
    assert ("0018", "0029") in pair_sets
