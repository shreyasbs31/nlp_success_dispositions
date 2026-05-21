"""Tests for event_models — schema invariants."""

from __future__ import annotations

import json

from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    ChannelState,
    Conflict,
    ConflictKind,
    DialogState,
    EventEvidence,
    EventType,
    KNOWN_CHANNELS,
    PickupState,
    SIECSKind,
    SIECSState,
    SemanticEvent,
    Strength,
    TimeAnchor,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _mk_event(**overrides) -> SemanticEvent:
    base = dict(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        source_turn_index=5,
        source_text="kal jamaa kar dunga",
        canonical_tokens_used=("DEPOSIT.FUTURE.FIRST_PERSON",),
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.MEDIUM,
    )
    base.update(overrides)
    return SemanticEvent(**base)


def test_semantic_event_is_frozen() -> None:
    ev = _mk_event()
    try:
        ev.event_id = 99   # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("SemanticEvent should be frozen / immutable")


def test_semantic_event_to_dict_roundtrips_through_json() -> None:
    ev = _mk_event(
        time_anchor=TimeAnchor(
            canonical="TIME.TOMORROW_OR_YESTERDAY",
            surface="kal",
            turn_index=5,
            direction="AMBIGUOUS",
        ),
        evidence=(
            EventEvidence(
                turn_index=5,
                canonical="DEPOSIT.FUTURE.FIRST_PERSON",
                category="VERB.PAYMENT.FUTURE",
                surface="jamaa kar dunga",
                start=4,
                end=18,
            ),
        ),
    )
    d = ev.to_dict()
    s = json.dumps(d, ensure_ascii=False)
    loaded = json.loads(s)
    assert loaded["event_type"] == "PAYMENT_COMMITMENT"
    assert loaded["channel"] == "CHANNEL.BANK_CUSTOMER"
    assert loaded["aspect"] == "FUTURE"
    assert loaded["strength"] == "MEDIUM"
    assert loaded["time_anchor"]["canonical"] == "TIME.TOMORROW_OR_YESTERDAY"
    assert len(loaded["evidence"]) == 1


def test_known_channels_are_all_dotted_canonicals() -> None:
    for ch in KNOWN_CHANNELS:
        assert ch.startswith("CHANNEL."), ch


def test_dialog_state_to_dict_is_serialisable() -> None:
    ev = _mk_event()
    state = DialogState(
        events=(ev,),
        channel_states={
            "CHANNEL.BANK_CUSTOMER": ChannelState(channel="CHANNEL.BANK_CUSTOMER"),
        },
        si_ecs_state=SIECSState(),
        pickup_state=PickupState(),
        refused_channels=(),
        latest_commitment_event_id=0,
        strongest_commitment_event_id=0,
        latest_completion_event_id=None,
        conflicts=(
            Conflict(
                kind=ConflictKind.CHANNEL_SWITCH,
                event_ids=(0,),
                note="example",
            ),
        ),
        temporal_anchors=(),
    )
    blob = json.dumps(state.to_dict(), ensure_ascii=False)
    loaded = json.loads(blob)
    assert loaded["events"][0]["event_id"] == 0
    assert loaded["conflicts"][0]["kind"] == "CHANNEL_SWITCH"


def test_event_by_id_helper_works() -> None:
    ev0 = _mk_event(event_id=0)
    ev1 = _mk_event(event_id=1, source_turn_index=10)
    state = DialogState(
        events=(ev0, ev1),
        channel_states={},
        si_ecs_state=SIECSState(),
        pickup_state=PickupState(),
        refused_channels=(),
    )
    assert state.event_by_id(0) is ev0
    assert state.event_by_id(1) is ev1
    assert state.event_by_id(99) is None


def test_si_ecs_kind_values_are_unique() -> None:
    values = [k.value for k in SIECSKind]
    assert len(values) == len(set(values))


def test_strength_ordering_is_total() -> None:
    """The 4 strength values are kept in a clear total ordering so the
    state builder can pick a max."""
    values = [s.value for s in Strength]
    expected = ["VERY_WEAK", "WEAK", "MEDIUM", "STRONG"]
    assert values == expected
