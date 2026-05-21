"""dialog_state — events → DialogState.

The state builder is a pure reduction: given the immutable events list,
it produces a single ``DialogState`` snapshot describing the call's
end-state interpretation. It records *resolution* (which channel wins,
what's the latest commitment) and *conflict* (a refusal followed by a
commitment, a customer who claimed both past and future, a pickup
offered but never accepted).

Why pure reduction
------------------
1. Re-running it is cheap and deterministic.
2. Phase 4 disposition rules consume the final state; for debugging or
   per-turn analysis they can call ``evolve_state`` to get intermediate
   snapshots.
3. Conflict-resolution policy lives in one place, easy to audit.

Resolution policy
-----------------
Per channel, the customer-side commitment / completion / refusal flags
are aggregated independently. For the *winning* commitment across
channels, the policy is:

  1. Customer events dominate agent events.
  2. Among customer commitments: STRONG > MEDIUM > WEAK > VERY_WEAK.
  3. Within the same strength bucket: later turn wins.
  4. A PICKUP_ACCEPT event is treated as STRONG.
  5. A SOFT_COMMITMENT is at most WEAK.

The "latest commitment" is independently tracked: the customer-side
commitment with the highest source_turn_index regardless of strength.
The "strongest commitment" applies the policy above.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .event_models import (
    Conflict,
    ConflictKind,
    DialogState,
    ChannelState,
    EventType,
    PickupState,
    SIECSKind,
    SIECSState,
    SemanticEvent,
    Strength,
    TimeAnchor,
)
from ..preprocessing.normalize import NormalizedTranscript
from ..preprocessing.speaker_role import SpeakerRole


_STRENGTH_ORDER: Dict[Strength, int] = {
    Strength.VERY_WEAK: 0,
    Strength.WEAK: 1,
    Strength.MEDIUM: 2,
    Strength.STRONG: 3,
}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def build_dialog_state(
    events: Tuple[SemanticEvent, ...] | List[SemanticEvent],
) -> DialogState:
    """Reduce a list of events into a final DialogState snapshot."""
    events = tuple(events)
    channel_states = _build_channel_states(events)
    si_ecs_state = _build_si_ecs_state(events)
    pickup_state = _build_pickup_state(events)
    refused_channels = _build_refused_channels(events)
    latest_commit, strongest_commit = _resolve_commitments(events)
    latest_completion = _resolve_latest_completion(events)
    conflicts = _detect_conflicts(events, channel_states, pickup_state)
    temporal_anchors = _collect_time_anchors(events)

    return DialogState(
        events=events,
        channel_states=channel_states,
        si_ecs_state=si_ecs_state,
        pickup_state=pickup_state,
        refused_channels=refused_channels,
        latest_commitment_event_id=latest_commit.event_id if latest_commit else None,
        strongest_commitment_event_id=strongest_commit.event_id
        if strongest_commit
        else None,
        latest_completion_event_id=latest_completion.event_id
        if latest_completion
        else None,
        conflicts=conflicts,
        temporal_anchors=temporal_anchors,
    )


def evolve_state(
    events: Tuple[SemanticEvent, ...] | List[SemanticEvent],
) -> Tuple[DialogState, ...]:
    """Return per-turn snapshots of dialog state, in turn order.

    Each snapshot is the state derived from all events whose
    ``source_turn_index`` is <= the snapshot's turn index. Useful for
    debugging and for visualising how the call evolves."""
    events = tuple(events)
    if not events:
        return (build_dialog_state(events),)
    max_turn = max(e.source_turn_index for e in events)
    snapshots: List[DialogState] = []
    for i in range(max_turn + 1):
        upto = tuple(e for e in events if e.source_turn_index <= i)
        snapshots.append(build_dialog_state(upto))
    return tuple(snapshots)


def build_for_transcript(
    transcript: NormalizedTranscript,
    events: Tuple[SemanticEvent, ...] | List[SemanticEvent],
) -> DialogState:
    """Convenience entry that ties events to a transcript (currently a
    pass-through to ``build_dialog_state``; reserved for future
    enhancements that need transcript-level metadata)."""
    _ = transcript
    return build_dialog_state(events)


# ---------------------------------------------------------------------------
# Channel state aggregation
# ---------------------------------------------------------------------------


def _build_channel_states(
    events: Tuple[SemanticEvent, ...],
) -> Dict[str, ChannelState]:
    accum: Dict[str, dict] = {}

    def _ensure(ch: str) -> dict:
        if ch not in accum:
            accum[ch] = {
                "channel": ch,
                "customer_committed": False,
                "customer_completed": False,
                "customer_refused": False,
                "agent_mentioned": False,
                "latest_commitment_turn": -1,
                "latest_completion_turn": -1,
                "latest_refusal_turn": -1,
                "strongest_strength": Strength.VERY_WEAK,
                "evidence_event_ids": [],
            }
        return accum[ch]

    for ev in events:
        ch = ev.channel
        if not ch:
            continue
        d = _ensure(ch)
        d["evidence_event_ids"].append(ev.event_id)

        if ev.event_type == EventType.CHANNEL_MENTION:
            if ev.speaker_role == SpeakerRole.AGENT:
                d["agent_mentioned"] = True
        elif ev.event_type == EventType.CHANNEL_REFUSAL:
            if ev.speaker_role == SpeakerRole.CUSTOMER:
                d["customer_refused"] = True
                d["latest_refusal_turn"] = max(
                    d["latest_refusal_turn"], ev.source_turn_index
                )
        elif ev.event_type == EventType.PAYMENT_COMPLETED:
            if ev.speaker_role == SpeakerRole.CUSTOMER:
                d["customer_completed"] = True
                d["latest_completion_turn"] = max(
                    d["latest_completion_turn"], ev.source_turn_index
                )
                if _STRENGTH_ORDER[ev.strength] > _STRENGTH_ORDER[d["strongest_strength"]]:
                    d["strongest_strength"] = ev.strength
        elif ev.event_type in (
            EventType.PAYMENT_COMMITMENT,
            EventType.SOFT_COMMITMENT,
            EventType.PICKUP_ACCEPT,
        ):
            if ev.speaker_role == SpeakerRole.CUSTOMER:
                d["customer_committed"] = True
                d["latest_commitment_turn"] = max(
                    d["latest_commitment_turn"], ev.source_turn_index
                )
                if _STRENGTH_ORDER[ev.strength] > _STRENGTH_ORDER[d["strongest_strength"]]:
                    d["strongest_strength"] = ev.strength
        elif ev.event_type == EventType.LINK_SENT:
            d["agent_mentioned"] = True
        elif ev.event_type == EventType.PICKUP_OFFER:
            d["agent_mentioned"] = True

    return {
        ch: ChannelState(
            channel=d["channel"],
            customer_committed=d["customer_committed"],
            customer_completed=d["customer_completed"],
            customer_refused=d["customer_refused"],
            agent_mentioned=d["agent_mentioned"],
            latest_commitment_turn=d["latest_commitment_turn"],
            latest_completion_turn=d["latest_completion_turn"],
            latest_refusal_turn=d["latest_refusal_turn"],
            strongest_strength=d["strongest_strength"],
            evidence_event_ids=tuple(d["evidence_event_ids"]),
        )
        for ch, d in accum.items()
    }


# ---------------------------------------------------------------------------
# SI-ECS state
# ---------------------------------------------------------------------------


def _build_si_ecs_state(events: Tuple[SemanticEvent, ...]) -> SIECSState:
    active = False
    fund = False
    mandate = False
    bouncing = False
    deduction_past = False
    deduction_future = False
    evidence_ids: List[int] = []

    for ev in events:
        contributed = False
        if ev.event_type == EventType.SI_ECS_FRAME:
            if ev.si_ecs_kind == SIECSKind.ACTIVE:
                active = True
                contributed = True
            elif ev.si_ecs_kind == SIECSKind.FUND_AVAILABLE:
                fund = True
                contributed = True
            elif ev.si_ecs_kind == SIECSKind.MANDATE:
                mandate = True
                contributed = True
            elif ev.si_ecs_kind == SIECSKind.BOUNCING:
                bouncing = True
                contributed = True
        elif (
            ev.channel == "CHANNEL.SI_ECS"
            and ev.event_type == EventType.PAYMENT_COMPLETED
            and ev.speaker_role == SpeakerRole.CUSTOMER
        ):
            deduction_past = True
            contributed = True
        elif (
            ev.channel == "CHANNEL.SI_ECS"
            and ev.event_type in (EventType.PAYMENT_COMMITMENT, EventType.SOFT_COMMITMENT)
            and ev.speaker_role == SpeakerRole.CUSTOMER
        ):
            deduction_future = True
            contributed = True

        if contributed:
            evidence_ids.append(ev.event_id)

    return SIECSState(
        active_mentioned=active,
        fund_available=fund,
        mandate_mentioned=mandate,
        bouncing_mentioned=bouncing,
        deduction_past=deduction_past,
        deduction_future=deduction_future,
        evidence_event_ids=tuple(evidence_ids),
    )


# ---------------------------------------------------------------------------
# Pickup state
# ---------------------------------------------------------------------------


def _build_pickup_state(events: Tuple[SemanticEvent, ...]) -> PickupState:
    offer_ids: List[int] = []
    accept_ids: List[int] = []
    address_ids: List[int] = []
    for ev in events:
        if ev.event_type == EventType.PICKUP_OFFER:
            offer_ids.append(ev.event_id)
        elif ev.event_type == EventType.PICKUP_ACCEPT:
            accept_ids.append(ev.event_id)
        elif ev.event_type == EventType.ADDRESS_EXCHANGE:
            address_ids.append(ev.event_id)
    return PickupState(
        offered=bool(offer_ids),
        accepted=bool(accept_ids),
        address_exchanged=bool(address_ids),
        offer_event_ids=tuple(offer_ids),
        accept_event_ids=tuple(accept_ids),
        address_event_ids=tuple(address_ids),
    )


# ---------------------------------------------------------------------------
# Refused channels
# ---------------------------------------------------------------------------


def _build_refused_channels(events: Tuple[SemanticEvent, ...]) -> Tuple[str, ...]:
    seen: List[str] = []
    for ev in events:
        if (
            ev.event_type == EventType.CHANNEL_REFUSAL
            and ev.speaker_role == SpeakerRole.CUSTOMER
            and ev.channel
            and ev.channel not in seen
        ):
            seen.append(ev.channel)
    return tuple(seen)


# ---------------------------------------------------------------------------
# Commitment resolution
# ---------------------------------------------------------------------------


def _resolve_commitments(
    events: Tuple[SemanticEvent, ...],
) -> Tuple[Optional[SemanticEvent], Optional[SemanticEvent]]:
    """Return (latest_commitment, strongest_commitment).

    Both are customer-side commitments (or PICKUP_ACCEPT, treated as a
    commitment for resolution purposes).

    Notes:
      * ``strongest_commitment`` is resolved purely on strength.
        Recency is NOT used as a tiebreaker — a later "ok" should
        never sway against an earlier strong commitment.
      * ``latest_commitment`` remains turn-ordered by definition
        (that's what "latest" means) and is kept on dialog state as
        a queryable view, but the disposition pipeline does not use
        it as a decision factor.
    """
    candidates = [
        ev
        for ev in events
        if ev.speaker_role == SpeakerRole.CUSTOMER
        and ev.event_type
        in (
            EventType.PAYMENT_COMMITMENT,
            EventType.SOFT_COMMITMENT,
            EventType.PICKUP_ACCEPT,
        )
    ]
    if not candidates:
        return None, None

    latest = max(candidates, key=lambda e: (e.source_turn_index, e.event_id))
    strongest = max(
        candidates,
        key=lambda e: (
            _STRENGTH_ORDER[e.strength],
            len(e.evidence),
            e.event_id,
        ),
    )
    return latest, strongest


def _resolve_latest_completion(
    events: Tuple[SemanticEvent, ...],
) -> Optional[SemanticEvent]:
    candidates = [
        ev
        for ev in events
        if ev.speaker_role == SpeakerRole.CUSTOMER
        and ev.event_type == EventType.PAYMENT_COMPLETED
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda e: (e.source_turn_index, e.event_id))


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------


def _detect_conflicts(
    events: Tuple[SemanticEvent, ...],
    channel_states: Dict[str, ChannelState],
    pickup_state: PickupState,
) -> Tuple[Conflict, ...]:
    out: List[Conflict] = []

    # 1) Channel switch: two distinct customer commitments on different
    #    channels, both at WEAK or above, at different turns.
    commits = [
        e
        for e in events
        if e.speaker_role == SpeakerRole.CUSTOMER
        and e.event_type
        in (EventType.PAYMENT_COMMITMENT, EventType.PICKUP_ACCEPT)
        and _STRENGTH_ORDER[e.strength] >= _STRENGTH_ORDER[Strength.WEAK]
        and e.channel
    ]
    by_channel: Dict[str, List[SemanticEvent]] = {}
    for c in commits:
        assert c.channel is not None
        by_channel.setdefault(c.channel, []).append(c)
    if len(by_channel) > 1:
        ordered = sorted(commits, key=lambda e: (e.source_turn_index, e.event_id))
        out.append(
            Conflict(
                kind=ConflictKind.CHANNEL_SWITCH,
                event_ids=tuple(e.event_id for e in ordered),
                note=(
                    f"Customer committed to {len(by_channel)} different channels: "
                    f"{sorted(by_channel.keys())}."
                ),
            )
        )

    # 2) Refusal-then-commitment for the SAME channel.
    for ch, state in channel_states.items():
        if (
            state.customer_refused
            and state.customer_committed
            and state.latest_commitment_turn > state.latest_refusal_turn
        ):
            ids = tuple(state.evidence_event_ids)
            out.append(
                Conflict(
                    kind=ConflictKind.REFUSAL_THEN_COMMITMENT,
                    event_ids=ids,
                    note=f"Customer refused then committed on {ch}.",
                )
            )
        elif (
            state.customer_refused
            and state.customer_committed
            and state.latest_refusal_turn > state.latest_commitment_turn
        ):
            ids = tuple(state.evidence_event_ids)
            out.append(
                Conflict(
                    kind=ConflictKind.COMMITMENT_THEN_REFUSAL,
                    event_ids=ids,
                    note=f"Customer committed then refused on {ch}.",
                )
            )

    # 3) Past-AND-future on the same channel by the customer (commits
    #    both having happened AND being about to happen).
    for ch, state in channel_states.items():
        if state.customer_completed and state.customer_committed:
            ids = tuple(state.evidence_event_ids)
            out.append(
                Conflict(
                    kind=ConflictKind.PAST_AND_FUTURE_BOTH,
                    event_ids=ids,
                    note=f"Customer reports both completed AND committed for {ch}.",
                )
            )

    # 4) Pickup offered but never accepted.
    if pickup_state.offered and not pickup_state.accepted:
        out.append(
            Conflict(
                kind=ConflictKind.PICKUP_OFFER_NOT_ACCEPTED,
                event_ids=tuple(pickup_state.offer_event_ids),
                note="Agent offered pickup but customer did not accept.",
            )
        )

    # 5) Tense-ambiguous: any event whose time_anchor canonical is
    #    direction-ambiguous (कल / परसो) AND no co-occurring aspect-
    #    bearing verb in the same turn.
    for ev in events:
        if ev.time_anchor is None:
            continue
        if ev.time_anchor.canonical in (
            "TIME.TOMORROW_OR_YESTERDAY",
            "TIME.DAY_AFTER_OR_BEFORE",
        ) and ev.aspect == "UNRESOLVED":
            out.append(
                Conflict(
                    kind=ConflictKind.TENSE_AMBIGUOUS,
                    event_ids=(ev.event_id,),
                    note=(
                        f"Time anchor {ev.time_anchor.canonical} is ambiguous "
                        f"and event aspect is UNRESOLVED."
                    ),
                )
            )

    return tuple(out)


def _collect_time_anchors(
    events: Tuple[SemanticEvent, ...],
) -> Tuple[TimeAnchor, ...]:
    seen: List[TimeAnchor] = []
    for ev in events:
        if ev.time_anchor is None:
            continue
        key = (ev.time_anchor.turn_index, ev.time_anchor.canonical)
        if any((t.turn_index, t.canonical) == key for t in seen):
            continue
        seen.append(ev.time_anchor)
    return tuple(seen)
