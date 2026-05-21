"""Tests for dialog_state — aggregation and conflict resolution."""

from __future__ import annotations

from nlp_engine.semantics.dialog_state import build_dialog_state, evolve_state
from nlp_engine.semantics.event_extractor import extract_events
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    ConflictKind,
    EventType,
    SemanticEvent,
    Strength,
)
from nlp_engine.preprocessing.normalize import normalize_file, normalize_text
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _mk(**kw) -> SemanticEvent:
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


def _make_transcript(turns_text):
    header = """\
======================================================================
Account: Test
Call: Test
File: x.wav
Transcript ID: 0000
Language: hi
Duration: 0m 30s
Confidence: 0.9
======================================================================

--- Speaker Transcript ---

"""
    lines = []
    for i, (sp, text) in enumerate(turns_text):
        start = i * 5.0
        end = start + 5.0
        lines.append(
            f"[{int(start // 60):02d}:{start % 60:06.3f} --> "
            f"{int(end // 60):02d}:{end % 60:06.3f}] {sp} conf=0.9:"
        )
        lines.append(f"  {text}")
        lines.append("")
    return header + "\n".join(lines)


# ---------------------------------------------------------------------------
# Channel state aggregation
# ---------------------------------------------------------------------------


def test_committed_channel_is_tracked() -> None:
    ev = _mk(
        event_id=0,
        channel="CHANNEL.BANK_CUSTOMER",
        source_turn_index=3,
        strength=Strength.MEDIUM,
    )
    state = build_dialog_state((ev,))
    cs = state.channel_states["CHANNEL.BANK_CUSTOMER"]
    assert cs.customer_committed
    assert not cs.customer_completed
    assert not cs.customer_refused
    assert cs.latest_commitment_turn == 3
    assert cs.strongest_strength == Strength.MEDIUM


def test_strongest_commitment_is_pure_strength_not_recency() -> None:
    """A later but weaker commitment must NOT override an earlier
    stronger one. Recency is intentionally not used as a tiebreaker
    for strongest_commitment. latest_commitment is still definitional
    (turn-ordered) but the disposition pipeline does not bias on it."""
    e_weak_recent = _mk(
        event_id=0,
        channel="CHANNEL.ONLINE_LINK",
        source_turn_index=10,
        strength=Strength.WEAK,
    )
    e_strong_early = _mk(
        event_id=1,
        channel="CHANNEL.BANK_CUSTOMER",
        source_turn_index=3,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((e_weak_recent, e_strong_early))
    strongest = state.strongest_commitment()
    latest = state.latest_commitment()
    assert strongest is not None
    assert strongest.event_id == 1   # strength wins
    assert latest is not None
    assert latest.event_id == 0      # latest is still definitional


# ---------------------------------------------------------------------------
# Refusal handling
# ---------------------------------------------------------------------------


def test_refusal_recorded_in_refused_channels() -> None:
    ev = _mk(
        event_id=0,
        event_type=EventType.CHANNEL_REFUSAL,
        channel="CHANNEL.ONLINE_GENERIC",
        source_turn_index=2,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev,))
    assert "CHANNEL.ONLINE_GENERIC" in state.refused_channels
    assert state.channel_states["CHANNEL.ONLINE_GENERIC"].customer_refused


def test_refusal_does_not_remove_commitment_on_different_channel() -> None:
    ev_ref = _mk(
        event_id=0,
        event_type=EventType.CHANNEL_REFUSAL,
        channel="CHANNEL.ONLINE_GENERIC",
        source_turn_index=2,
        strength=Strength.STRONG,
    )
    ev_commit = _mk(
        event_id=1,
        channel="CHANNEL.BRANCH_GC",
        source_turn_index=5,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev_ref, ev_commit))
    sc = state.strongest_commitment()
    assert sc is not None
    assert sc.channel == "CHANNEL.BRANCH_GC"
    assert "CHANNEL.ONLINE_GENERIC" in state.refused_channels


def test_refusal_then_commitment_on_same_channel_is_a_conflict() -> None:
    ev_ref = _mk(
        event_id=0,
        event_type=EventType.CHANNEL_REFUSAL,
        channel="CHANNEL.BANK_CUSTOMER",
        source_turn_index=2,
        strength=Strength.STRONG,
    )
    ev_commit = _mk(
        event_id=1,
        channel="CHANNEL.BANK_CUSTOMER",
        source_turn_index=5,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((ev_ref, ev_commit))
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.REFUSAL_THEN_COMMITMENT in kinds


# ---------------------------------------------------------------------------
# Channel switch conflict
# ---------------------------------------------------------------------------


def test_channel_switch_conflict_recorded() -> None:
    e1 = _mk(
        event_id=0,
        channel="CHANNEL.BRANCH_GC",
        source_turn_index=5,
        strength=Strength.MEDIUM,
    )
    e2 = _mk(
        event_id=1,
        channel="CHANNEL.ONLINE_LINK",
        source_turn_index=15,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((e1, e2))
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.CHANNEL_SWITCH in kinds
    # Strongest still wins by strength then recency.
    strongest = state.strongest_commitment()
    assert strongest is not None
    assert strongest.channel == "CHANNEL.ONLINE_LINK"


# ---------------------------------------------------------------------------
# Pickup state
# ---------------------------------------------------------------------------


def test_pickup_state_offer_only_records_unaccepted_conflict() -> None:
    offer = _mk(
        event_id=0,
        event_type=EventType.PICKUP_OFFER,
        speaker_role=SpeakerRole.AGENT,
        actor=Actor.GCLI_REP,
        channel="CHANNEL.PICKUP",
        source_turn_index=4,
    )
    state = build_dialog_state((offer,))
    assert state.pickup_state.offered
    assert not state.pickup_state.accepted
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.PICKUP_OFFER_NOT_ACCEPTED in kinds


def test_pickup_offer_plus_accept_no_conflict() -> None:
    offer = _mk(
        event_id=0,
        event_type=EventType.PICKUP_OFFER,
        speaker_role=SpeakerRole.AGENT,
        actor=Actor.GCLI_REP,
        channel="CHANNEL.PICKUP",
        source_turn_index=4,
    )
    accept = _mk(
        event_id=1,
        event_type=EventType.PICKUP_ACCEPT,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        channel="CHANNEL.PICKUP",
        source_turn_index=5,
        strength=Strength.STRONG,
        bound_event_ids=(0,),
    )
    state = build_dialog_state((offer, accept))
    assert state.pickup_state.offered
    assert state.pickup_state.accepted
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.PICKUP_OFFER_NOT_ACCEPTED not in kinds


# ---------------------------------------------------------------------------
# Past-and-future on the same channel
# ---------------------------------------------------------------------------


def test_past_and_future_on_same_channel_conflict() -> None:
    e_past = _mk(
        event_id=0,
        event_type=EventType.PAYMENT_COMPLETED,
        channel="CHANNEL.BANK_CUSTOMER",
        aspect=Aspect.PAST,
        source_turn_index=3,
        strength=Strength.STRONG,
    )
    e_future = _mk(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        channel="CHANNEL.BANK_CUSTOMER",
        aspect=Aspect.FUTURE,
        source_turn_index=8,
        strength=Strength.STRONG,
    )
    state = build_dialog_state((e_past, e_future))
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.PAST_AND_FUTURE_BOTH in kinds


# ---------------------------------------------------------------------------
# Sequential evolution
# ---------------------------------------------------------------------------


def test_evolve_state_produces_per_turn_snapshots() -> None:
    e1 = _mk(event_id=0, source_turn_index=2, channel="CHANNEL.BANK_CUSTOMER")
    e2 = _mk(event_id=1, source_turn_index=5, channel="CHANNEL.ONLINE_LINK")
    snapshots = evolve_state((e1, e2))
    assert len(snapshots) == 6   # turns 0..5
    assert snapshots[0].latest_commitment() is None
    assert snapshots[2].latest_commitment() is not None
    assert snapshots[2].latest_commitment().channel == "CHANNEL.BANK_CUSTOMER"
    assert snapshots[5].latest_commitment().channel == "CHANNEL.ONLINE_LINK"


# ---------------------------------------------------------------------------
# Real-transcript expectations
# ---------------------------------------------------------------------------


def test_real_F21422_pickup_committed_with_conflict(transcript_paths) -> None:
    """F21422: BRANCH committed first, then PICKUP accepted — must produce
    a CHANNEL_SWITCH conflict and pickup_state=offered+accepted."""
    nt = normalize_file(transcript_paths["F21422"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    assert state.pickup_state.offered
    assert state.pickup_state.accepted
    kinds = {c.kind for c in state.conflicts}
    assert ConflictKind.CHANNEL_SWITCH in kinds


def test_real_F21449_strongest_is_advisor(transcript_paths) -> None:
    nt = normalize_file(transcript_paths["F21449"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    strongest = state.strongest_commitment()
    assert strongest is not None
    assert strongest.channel == "CHANNEL.ADVISOR_OWN"


def test_real_F21731C_branch_dominates_over_online_refusal(
    transcript_paths,
) -> None:
    nt = normalize_file(transcript_paths["F21731C"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    strongest = state.strongest_commitment()
    assert strongest is not None
    assert strongest.channel == "CHANNEL.BRANCH_GC"
    assert "CHANNEL.ONLINE_GENERIC" in state.refused_channels


def test_real_F21731E_si_ecs_state_records_fund_available(
    transcript_paths,
) -> None:
    nt = normalize_file(transcript_paths["F21731E"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    assert state.si_ecs_state.fund_available or state.si_ecs_state.active_mentioned
    assert state.si_ecs_state.deduction_future


def test_real_F21785O_latest_commitment_is_passive_online(
    transcript_paths,
) -> None:
    nt = normalize_file(transcript_paths["F21785O"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    latest = state.latest_commitment()
    assert latest is not None
    assert latest.channel == "CHANNEL.ONLINE_LINK"


def test_real_F21589_completion_event_resolved_to_bank(
    transcript_paths,
) -> None:
    nt = normalize_file(transcript_paths["F21589"])
    events = extract_events(nt)
    state = build_dialog_state(events)
    completion = state.latest_completion()
    # latest_completion might be a later event with no channel; check
    # the channel state directly.
    assert "CHANNEL.BANK_CUSTOMER" in state.channel_states
    assert state.channel_states["CHANNEL.BANK_CUSTOMER"].customer_completed
