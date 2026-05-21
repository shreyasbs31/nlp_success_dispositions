"""Tests for nlp_engine.review_routing."""

from __future__ import annotations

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
from nlp_engine.evaluation.review_routing import (
    ReviewPolicy,
    ReviewRecommendation,
    route_all,
    route_decision,
    threshold_scan,
)


def _decision(
    *,
    code: str = "0024",
    confidence: float = 0.85,
    flags: tuple = (),
) -> FinalDispositionDecision:
    cand = DispositionCandidate(
        code=code,
        name=code,
        family=family_for_code(code),
        supporting_event_ids=(),
        supporting_channels=(),
        rule_notes="test",
        reasoning=("test",),
        confidence=ConfidenceBreakdown(
            base=confidence, adjustments=(), score=confidence
        ),
        is_winner=True,
    )
    flag_objs = tuple(AmbiguityFlag(kind=k, note=k.value) for k in flags)
    return FinalDispositionDecision(
        disposition_code=code,
        disposition_name=code,
        confidence=confidence,
        candidates=(cand,),
        decision_trace=DecisionTrace(steps=()),
        ambiguity_flags=flag_objs,
        winner=cand,
    )


# ---------------------------------------------------------------------------
# Single-decision routing
# ---------------------------------------------------------------------------


def test_high_confidence_no_flags_auto_approve() -> None:
    v = route_decision("T1", _decision(confidence=0.95))
    assert v.recommendation == ReviewRecommendation.AUTO_APPROVE


def test_medium_confidence_review() -> None:
    v = route_decision("T1", _decision(confidence=0.60))
    assert v.recommendation == ReviewRecommendation.REVIEW


def test_low_confidence_reject() -> None:
    v = route_decision("T1", _decision(confidence=0.25))
    assert v.recommendation == ReviewRecommendation.REJECT


def test_no_payment_evidence_forces_reject() -> None:
    """Even at high confidence, NO_PAYMENT_EVIDENCE → REJECT."""
    v = route_decision(
        "T1",
        _decision(
            confidence=0.95,
            flags=(AmbiguityKind.NO_PAYMENT_EVIDENCE,),
        ),
    )
    assert v.recommendation == ReviewRecommendation.REJECT
    assert "NO_PAYMENT_EVIDENCE".lower() in " ".join(
        f.value for f in v.triggered_flags
    )


def test_default_fallback_flag_rejects() -> None:
    v = route_decision(
        "T1",
        _decision(
            confidence=0.95,
            flags=(AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS,),
        ),
    )
    assert v.recommendation == ReviewRecommendation.REJECT


def test_blocking_flag_overrides_auto_approve() -> None:
    """A blocking flag should force REVIEW even at high confidence."""
    v = route_decision(
        "T1",
        _decision(
            confidence=0.95,
            flags=(AmbiguityKind.UNRESOLVED_CHANNEL,),
        ),
    )
    assert v.recommendation == ReviewRecommendation.REVIEW
    assert "blocking" in v.reason.lower()


def test_blocking_flag_does_not_force_when_already_in_review_band() -> None:
    """At medium confidence + blocking flag → still REVIEW (already there)."""
    v = route_decision(
        "T1",
        _decision(
            confidence=0.60,
            flags=(AmbiguityKind.UNRESOLVED_CHANNEL,),
        ),
    )
    assert v.recommendation == ReviewRecommendation.REVIEW


def test_channel_switch_alone_does_not_block() -> None:
    """CHANNEL_SWITCH_DETECTED is informational, not blocking."""
    v = route_decision(
        "T1",
        _decision(
            confidence=0.95,
            flags=(AmbiguityKind.CHANNEL_SWITCH_DETECTED,),
        ),
    )
    assert v.recommendation == ReviewRecommendation.AUTO_APPROVE


def test_multi_blocking_flag_reason_includes_all() -> None:
    v = route_decision(
        "T1",
        _decision(
            confidence=0.60,
            flags=(
                AmbiguityKind.UNRESOLVED_CHANNEL,
                AmbiguityKind.WEAK_EVIDENCE_ONLY,
            ),
        ),
    )
    assert v.recommendation == ReviewRecommendation.REVIEW
    assert "2 blocking flags" in v.reason


# ---------------------------------------------------------------------------
# Custom policies
# ---------------------------------------------------------------------------


def test_custom_threshold_changes_routing() -> None:
    decision = _decision(confidence=0.75)
    default_verdict = route_decision("T1", decision)
    assert default_verdict.recommendation == ReviewRecommendation.REVIEW

    strict_policy = ReviewPolicy(auto_approve_threshold=0.50)
    strict_verdict = route_decision("T1", decision, strict_policy)
    assert strict_verdict.recommendation == ReviewRecommendation.AUTO_APPROVE


# ---------------------------------------------------------------------------
# Bulk + threshold scan
# ---------------------------------------------------------------------------


def test_route_all_aggregates() -> None:
    decisions = [
        ("T1", _decision(confidence=0.95)),
        ("T2", _decision(confidence=0.50)),
        ("T3", _decision(confidence=0.20)),
    ]
    summary = route_all(decisions)
    assert summary.n_total == 3
    assert summary.n_auto_approve == 1
    assert summary.n_review == 1
    assert summary.n_reject == 1
    assert summary.auto_approve_pct == pytest.approx(1 / 3)


def test_threshold_scan_shape() -> None:
    decisions = [
        ("T1", _decision(confidence=0.95)),
        ("T2", _decision(confidence=0.75)),
        ("T3", _decision(confidence=0.50)),
    ]
    scan = threshold_scan(decisions, thresholds=(0.50, 0.80, 0.90))
    assert len(scan) == 3
    assert scan[0].n_auto_approve == 3   # all >= 0.50
    assert scan[1].n_auto_approve == 1   # only 0.95
    assert scan[2].n_auto_approve == 1   # only 0.95
