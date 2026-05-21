"""Tests for confidence_engine — additive interpretable scoring."""

from __future__ import annotations

from nlp_engine.disposition.confidence_engine import (
    base_score_for_strength,
    score_event_candidate,
    score_fallback_candidate,
    score_state_inferred_candidate,
)
from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.disposition.disposition_models import CONFIDENCE_TUNING, STRENGTH_BASE
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SemanticEvent,
    Strength,
    TimeAnchor,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _ev(**kw) -> SemanticEvent:
    base = dict(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        source_turn_index=5,
        source_text="kal bank mein jamaa kar dunga",
        canonical_tokens_used=(),
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.MEDIUM,
    )
    base.update(kw)
    return SemanticEvent(**base)


# ---------------------------------------------------------------------------
# Base score
# ---------------------------------------------------------------------------


def test_base_scores_match_tuning() -> None:
    assert base_score_for_strength(Strength.STRONG) == STRENGTH_BASE.STRONG
    assert base_score_for_strength(Strength.MEDIUM) == STRENGTH_BASE.MEDIUM
    assert base_score_for_strength(Strength.WEAK) == STRENGTH_BASE.WEAK
    assert base_score_for_strength(Strength.VERY_WEAK) == STRENGTH_BASE.VERY_WEAK


# ---------------------------------------------------------------------------
# Bonuses
# ---------------------------------------------------------------------------


def test_customer_origin_adds_bonus() -> None:
    ev = _ev()
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(ev, state)
    assert any(
        "Customer-originated" in a.reason for a in breakdown.adjustments
    )


def test_explicit_time_anchor_adds_bonus() -> None:
    ev = _ev(
        time_anchor=TimeAnchor(
            canonical="TIME.WITHIN_HOURS",
            surface="24 ghante",
            turn_index=5,
            direction="FUTURE",
        ),
    )
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(ev, state)
    assert any(
        "time anchor" in a.reason.lower() for a in breakdown.adjustments
    )


def test_explicit_channel_adds_bonus_unless_inherited() -> None:
    ev = _ev()
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(
        ev, state, inherited_channel_from_agent=False
    )
    assert any(
        "Channel resolved without agent fallback" in a.reason
        for a in breakdown.adjustments
    )
    breakdown_inherited = score_event_candidate(
        ev, state, inherited_channel_from_agent=True
    )
    assert not any(
        "Channel resolved without agent fallback" in a.reason
        for a in breakdown_inherited.adjustments
    )


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------


def test_unresolved_channel_penalty() -> None:
    ev = _ev(channel=None)
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(ev, state)
    assert any("Channel unresolved" in a.reason for a in breakdown.adjustments)
    assert breakdown.score < base_score_for_strength(Strength.MEDIUM)


def test_passive_commitment_penalty() -> None:
    ev = _ev(
        event_type=EventType.SOFT_COMMITMENT,
        strength=Strength.VERY_WEAK,
        notes="Passive commitment: ...",
    )
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(ev, state, is_passive=True)
    assert any(
        "Passive commitment" in a.reason for a in breakdown.adjustments
    )


def test_inherited_channel_penalty() -> None:
    ev = _ev(notes="Channel inherited (weakly) from prior agent turn.")
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(
        ev, state, inherited_channel_from_agent=True
    )
    assert any(
        "inherited from a prior agent prompt" in a.reason.lower()
        for a in breakdown.adjustments
    )


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


def test_score_is_clamped_at_ceiling() -> None:
    ev = _ev(
        strength=Strength.STRONG,
        time_anchor=TimeAnchor(
            canonical="TIME.WITHIN_HOURS",
            surface="24 ghante",
            turn_index=5,
            direction="FUTURE",
        ),
        evidence=(),
    )
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(ev, state)
    assert 0.10 <= breakdown.score <= 0.99


def test_score_is_clamped_at_floor() -> None:
    """A VERY_WEAK passive event with unresolved channel + several
    conflict penalties should not go below 0.10."""
    ev = _ev(
        strength=Strength.VERY_WEAK,
        channel=None,
        event_type=EventType.SOFT_COMMITMENT,
    )
    state = build_dialog_state((ev,))
    breakdown = score_event_candidate(
        ev, state, inherited_channel_from_agent=True, is_passive=True
    )
    assert breakdown.score >= 0.10


# ---------------------------------------------------------------------------
# State-derived + fallback scoring
# ---------------------------------------------------------------------------


def test_state_inferred_candidate_uses_explicit_base() -> None:
    ev = _ev()
    state = build_dialog_state((ev,))
    breakdown = score_state_inferred_candidate(
        0.65, state, reason_for_base="SI/ECS state-derived candidate."
    )
    assert breakdown.base == 0.65
    assert any(
        "SI/ECS state-derived" in a.reason for a in breakdown.adjustments
    )


def test_fallback_candidate_penalty_is_documented() -> None:
    breakdown = score_fallback_candidate(0.45, "No payment events extracted.")
    assert any(
        "No payment events" in a.reason for a in breakdown.adjustments
    )
    assert breakdown.score < 0.45
