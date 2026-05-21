"""Tests for disposition_mapper — candidate generation policies."""

from __future__ import annotations

from typing import List

from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.disposition.disposition_mapper import generate_candidates
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SemanticEvent,
    Strength,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _ev(**kw) -> SemanticEvent:
    base = dict(
        event_id=kw.pop("event_id", 0),
        event_type=kw.pop("event_type", EventType.PAYMENT_COMMITMENT),
        speaker_role=kw.pop("speaker_role", SpeakerRole.CUSTOMER),
        actor=kw.pop("actor", Actor.CUSTOMER),
        source_turn_index=kw.pop("source_turn_index", 0),
        source_text=kw.pop("source_text", ""),
        canonical_tokens_used=kw.pop("canonical_tokens_used", ()),
        aspect=kw.pop("aspect", Aspect.FUTURE),
        channel=kw.pop("channel", None),
        strength=kw.pop("strength", Strength.MEDIUM),
    )
    base.update(kw)
    return SemanticEvent(**base)


# ---------------------------------------------------------------------------
# Single-disposition candidate generation
# ---------------------------------------------------------------------------


def test_past_bank_completion_emits_0013() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    codes = [c.code for c in cands]
    assert "0013" in codes


def test_future_online_link_emits_0025() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    codes = [c.code for c in cands]
    assert "0025" in codes


def test_pickup_accept_emits_0021() -> None:
    accept = _ev(
        event_type=EventType.PICKUP_ACCEPT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.PICKUP",
        strength=Strength.STRONG,
    )
    state = build_dialog_state((accept,))
    cands = generate_candidates(state)
    assert any(c.code == "0021" for c in cands)


def test_advisor_future_emits_0022_with_actor() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ADVISOR_OWN",
        actor=Actor.ADVISOR,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    assert any(c.code == "0022" for c in cands)


def test_si_ecs_past_emits_0018_event_or_state() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.SI_ECS",
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    assert any(c.code == "0018" for c in cands)


def test_si_ecs_future_via_state_only_emits_0029() -> None:
    """No specific commitment event, but SI_ECS_FRAME(FUND_AVAILABLE)
    is present — the mapper should still emit a 0029 candidate from
    state."""
    frame = _ev(
        event_id=0,
        event_type=EventType.SI_ECS_FRAME,
        channel="CHANNEL.SI_ECS",
    )
    # We need a SemanticEvent with si_ecs_kind set so dialog_state
    # populates fund_available. Use the field directly via a frozen
    # dataclass replacement.
    from nlp_engine.semantics.event_models import SIECSKind
    frame_fa = SemanticEvent(
        event_id=0,
        event_type=EventType.SI_ECS_FRAME,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        source_turn_index=0,
        source_text="",
        canonical_tokens_used=("SI_ECS.FUND_AVAILABLE",),
        channel="CHANNEL.SI_ECS",
        si_ecs_kind=SIECSKind.FUND_AVAILABLE,
    )
    state = build_dialog_state((frame_fa,))
    cands = generate_candidates(state)
    assert any(c.code == "0029" for c in cands)


# ---------------------------------------------------------------------------
# Soft commitment → 0025 with reduced confidence
# ---------------------------------------------------------------------------


def test_soft_commitment_online_maps_to_0025_at_low_confidence() -> None:
    ev = _ev(
        event_type=EventType.SOFT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.VERY_WEAK,
        notes="Passive commitment: customer affirmed an agent offer on CHANNEL.ONLINE_LINK without using a future verb.",
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    online_cands = [c for c in cands if c.code == "0025"]
    assert online_cands
    assert online_cands[0].confidence.score < 0.50


# ---------------------------------------------------------------------------
# Unresolved channel handling
# ---------------------------------------------------------------------------


def test_unresolved_future_recovers_channel_from_dialog_state() -> None:
    """If a strong commitment has channel=None but channel_states has
    a committed channel from another event, the mapper should
    recover."""
    explicit = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        source_turn_index=2,
        strength=Strength.MEDIUM,
    )
    later_unresolved = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel=None,
        source_turn_index=5,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((explicit, later_unresolved))
    cands = generate_candidates(state)
    codes = [c.code for c in cands]
    # 0024 should be present (bank channel recovered).
    assert "0024" in codes


def test_unresolved_future_with_no_channel_state_defaults_to_0024() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel=None,
        strength=Strength.MEDIUM,
    )
    state = build_dialog_state((ev,))
    cands = generate_candidates(state)
    assert any(c.code == "0024" for c in cands)


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


def test_no_events_at_all_emits_fallback_0017() -> None:
    state = build_dialog_state(())
    cands = generate_candidates(state)
    assert len(cands) == 1
    assert cands[0].code == "0017"
    assert cands[0].supporting_event_ids == ()
    assert cands[0].confidence.score < 0.50


# ---------------------------------------------------------------------------
# Candidate deduplication
# ---------------------------------------------------------------------------


def test_same_code_candidates_are_merged() -> None:
    """Two events that both map to 0025 should produce ONE candidate
    with merged supporting_event_ids."""
    e1 = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.STRONG,
        source_turn_index=5,
    )
    e2 = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.MEDIUM,
        source_turn_index=10,
    )
    state = build_dialog_state((e1, e2))
    cands = generate_candidates(state)
    online = [c for c in cands if c.code == "0025"]
    assert len(online) == 1
    assert set(online[0].supporting_event_ids) >= {0}


# ---------------------------------------------------------------------------
# Past-dominates-future is enforced upstream in the decision engine,
# but the mapper should still emit both candidates (past completion
# and pickup accept on the same call, for example).
# ---------------------------------------------------------------------------


def test_mapper_emits_both_past_and_future_candidates() -> None:
    past = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    future = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.MEDIUM,
        source_turn_index=8,
    )
    state = build_dialog_state((past, future))
    cands = generate_candidates(state)
    codes = {c.code for c in cands}
    assert "0013" in codes
    assert "0025" in codes
