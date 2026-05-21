"""event_models — frozen data shapes for Phase 3.

This module contains **no logic**, only the schemas the rest of Phase 3
consumes:

  * Enums: ``EventType``, ``Aspect``, ``Strength``, ``Actor``,
    ``ConflictKind``
  * Atoms: ``EventEvidence``, ``TimeAnchor``
  * The central event: ``SemanticEvent``
  * Aggregations: ``ChannelState``, ``SIECSState``, ``PickupState``,
    ``Conflict``, ``DialogState``

Design notes
------------
1. **Frozen.** Every dataclass is frozen. Events are immutable atoms.
   Dialog state is a derived snapshot — recompute, never mutate.
2. **Canonical names are stored as strings.** The lexicon's canonical
   names are the public vocabulary; wrapping them in another enum
   would add brittleness without buying type safety.
3. **Channels live as Optional[str].** ``None`` means "channel not yet
   resolved" and is distinct from ``"CHANNEL.UNKNOWN"``. Phase 4
   consumers should pattern-match on prefix or membership in
   ``KNOWN_CHANNELS``.
4. **Evidence is structural, not just textual.** Each ``EventEvidence``
   row points to a specific canonical token at a specific offset, so a
   downstream consumer can reconstruct the chain end-to-end without
   re-running the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class EventType(str, Enum):
    """The closed set of event types the extractor can emit.

    The taxonomy is intentionally compact. Sub-cases like "online
    payment commitment" vs "branch payment commitment" are
    distinguished by the ``channel`` attribute on the same event
    type, not by a different EventType.
    """

    # Primary — directly map to disposition families
    PAYMENT_COMPLETED = "PAYMENT_COMPLETED"
    PAYMENT_COMMITMENT = "PAYMENT_COMMITMENT"

    # Supporting — contribute evidence to interpretation
    CHANNEL_MENTION = "CHANNEL_MENTION"
    CHANNEL_REFUSAL = "CHANNEL_REFUSAL"

    PICKUP_OFFER = "PICKUP_OFFER"
    PICKUP_ACCEPT = "PICKUP_ACCEPT"
    ADDRESS_EXCHANGE = "ADDRESS_EXCHANGE"

    LINK_SENT = "LINK_SENT"

    SI_ECS_FRAME = "SI_ECS_FRAME"

    AFFIRMATION = "AFFIRMATION"
    REFUSAL = "REFUSAL"

    SOFT_COMMITMENT = "SOFT_COMMITMENT"
    UNCERTAINTY = "UNCERTAINTY"


class Aspect(str, Enum):
    """Temporal aspect of a payment-related claim."""

    PAST = "PAST"          # already happened ("kar diya / kiya hai")
    FUTURE = "FUTURE"      # future commitment ("kar dunga / karenge")
    HABITUAL = "HABITUAL"  # routine action ("ले जाता है")
    MODAL = "MODAL"        # can/may ("kar sakta hu")
    UNRESOLVED = "UNRESOLVED"


class Strength(str, Enum):
    """Discrete commitment / claim intensity.

    Phase 4 turns this into a continuous confidence multiplier. Keeping
    Phase 3 categorical means rules are easy to write and test."""

    VERY_WEAK = "VERY_WEAK"  # bare affirmation following an agent prompt
    WEAK = "WEAK"            # "koshish karunga" / no channel & time
    MEDIUM = "MEDIUM"        # future verb + channel OR + time
    STRONG = "STRONG"        # "har haal mein" / "pakka" / channel + time


class Actor(str, Enum):
    """Who is performing the action the event describes.

    Distinct from ``speaker_role`` (who is speaking). The customer
    might be speaking ABOUT what their advisor will do — actor=ADVISOR,
    speaker_role=CUSTOMER.
    """

    CUSTOMER = "CUSTOMER"
    ADVISOR = "ADVISOR"             # customer's own advisor / agent / RM
    GCLI_REP = "GCLI_REP"           # company-side pickup person / representative
    BANK_REP = "BANK_REP"           # bank staff (rare)
    AGENT = "AGENT"                 # call-centre agent — almost never an actor
    SI_ECS_AUTOMATION = "SI_ECS_AUTOMATION"
    UNKNOWN = "UNKNOWN"


class ConflictKind(str, Enum):
    """Why two events sit in tension in dialog state."""

    CHANNEL_SWITCH = "CHANNEL_SWITCH"             # earlier channel superseded
    REFUSAL_THEN_COMMITMENT = "REFUSAL_THEN_COMMITMENT"
    COMMITMENT_THEN_REFUSAL = "COMMITMENT_THEN_REFUSAL"
    TENSE_AMBIGUOUS = "TENSE_AMBIGUOUS"           # "kal" without verb aspect
    PAST_AND_FUTURE_BOTH = "PAST_AND_FUTURE_BOTH" # customer claims both
    PICKUP_OFFER_NOT_ACCEPTED = "PICKUP_OFFER_NOT_ACCEPTED"


class SIECSKind(str, Enum):
    """Sub-axis on SI_ECS_FRAME events."""

    ACTIVE = "ACTIVE"
    FUND_AVAILABLE = "FUND_AVAILABLE"
    MANDATE = "MANDATE"
    BOUNCING = "BOUNCING"


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventEvidence:
    """One canonical-token citation supporting an event.

    Offsets are into ``NormalizedTurn.raw_text`` of the cited turn.
    """

    turn_index: int
    canonical: str
    category: str
    surface: str
    start: int
    end: int


@dataclass(frozen=True)
class TimeAnchor:
    """A time reference attached to an event.

    ``direction`` records whether the time is *past-leaning*,
    *future-leaning*, or *ambiguous*. ``कल`` and ``परसो`` are inherently
    ambiguous in Hindi/Hinglish and are tagged AMBIGUOUS; Phase 4 will
    resolve direction by verb-aspect proximity at decision time.
    """

    canonical: str       # e.g. "TIME.WITHIN_HOURS"
    surface: str
    turn_index: int
    direction: str = "AMBIGUOUS"   # PAST / FUTURE / AMBIGUOUS


# ---------------------------------------------------------------------------
# SemanticEvent — the central immutable record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticEvent:
    """A single domain-semantic event extracted from one or more turns.

    Cross-turn events (PICKUP_ACCEPT bound to a prior PICKUP_OFFER) use
    ``source_turn_index`` for the primary turn and ``bound_event_ids``
    to reference the related events.
    """

    event_id: int
    event_type: EventType
    speaker_role: SpeakerRole
    actor: Actor
    source_turn_index: int
    source_text: str
    canonical_tokens_used: Tuple[str, ...]
    aspect: Aspect = Aspect.UNRESOLVED
    channel: Optional[str] = None        # canonical CHANNEL.* name
    instrument: Optional[str] = None     # canonical INSTRUMENT.* name
    time_anchor: Optional[TimeAnchor] = None
    strength: Strength = Strength.MEDIUM
    si_ecs_kind: Optional[SIECSKind] = None   # only set on SI_ECS_FRAME events
    evidence: Tuple[EventEvidence, ...] = ()
    bound_event_ids: Tuple[int, ...] = ()
    uncertain: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "speaker_role": self.speaker_role.value,
            "actor": self.actor.value,
            "source_turn_index": self.source_turn_index,
            "source_text": self.source_text,
            "canonical_tokens_used": list(self.canonical_tokens_used),
            "aspect": self.aspect.value,
            "channel": self.channel,
            "instrument": self.instrument,
            "time_anchor": (
                {
                    "canonical": self.time_anchor.canonical,
                    "surface": self.time_anchor.surface,
                    "turn_index": self.time_anchor.turn_index,
                    "direction": self.time_anchor.direction,
                }
                if self.time_anchor
                else None
            ),
            "strength": self.strength.value,
            "si_ecs_kind": self.si_ecs_kind.value if self.si_ecs_kind else None,
            "evidence": [
                {
                    "turn_index": e.turn_index,
                    "canonical": e.canonical,
                    "category": e.category,
                    "surface": e.surface,
                    "start": e.start,
                    "end": e.end,
                }
                for e in self.evidence
            ],
            "bound_event_ids": list(self.bound_event_ids),
            "uncertain": self.uncertain,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Aggregated state (derived from events)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelState:
    """Per-channel summary derived from events.

    A single channel can simultaneously have:
      * a customer-side commitment   (customer_committed)
      * a customer-side completion   (customer_completed)
      * a refusal somewhere in the call (customer_refused)

    The three are independent flags, not mutually exclusive.
    """

    channel: str
    customer_committed: bool = False
    customer_completed: bool = False
    customer_refused: bool = False
    agent_mentioned: bool = False
    latest_commitment_turn: int = -1
    latest_completion_turn: int = -1
    latest_refusal_turn: int = -1
    strongest_strength: Strength = Strength.VERY_WEAK
    evidence_event_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class SIECSState:
    """Aggregated SI-ECS context flags."""

    active_mentioned: bool = False
    fund_available: bool = False
    mandate_mentioned: bool = False
    bouncing_mentioned: bool = False
    deduction_past: bool = False
    deduction_future: bool = False
    evidence_event_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class PickupState:
    """State of the pickup negotiation thread."""

    offered: bool = False
    accepted: bool = False
    address_exchanged: bool = False
    offer_event_ids: Tuple[int, ...] = ()
    accept_event_ids: Tuple[int, ...] = ()
    address_event_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Conflict:
    """A recorded tension between two or more events in dialog state."""

    kind: ConflictKind
    event_ids: Tuple[int, ...]
    note: str = ""


@dataclass(frozen=True)
class DialogState:
    """End-of-call interpretation. Recomputable from events at any time.

    All collections here are tuples / frozen dicts so the whole thing
    is hashable / sharable across threads / safely cached.
    """

    events: Tuple[SemanticEvent, ...]
    channel_states: Dict[str, ChannelState]
    si_ecs_state: SIECSState
    pickup_state: PickupState
    refused_channels: Tuple[str, ...]
    latest_commitment_event_id: Optional[int] = None
    strongest_commitment_event_id: Optional[int] = None
    latest_completion_event_id: Optional[int] = None
    conflicts: Tuple[Conflict, ...] = ()
    temporal_anchors: Tuple[TimeAnchor, ...] = ()

    # -- convenience views -------------------------------------------------

    def events_by_type(self, event_type: EventType) -> Tuple[SemanticEvent, ...]:
        return tuple(e for e in self.events if e.event_type == event_type)

    def customer_events(self) -> Tuple[SemanticEvent, ...]:
        return tuple(e for e in self.events if e.speaker_role == SpeakerRole.CUSTOMER)

    def agent_events(self) -> Tuple[SemanticEvent, ...]:
        return tuple(e for e in self.events if e.speaker_role == SpeakerRole.AGENT)

    def event_by_id(self, event_id: int) -> Optional[SemanticEvent]:
        for e in self.events:
            if e.event_id == event_id:
                return e
        return None

    def latest_commitment(self) -> Optional[SemanticEvent]:
        if self.latest_commitment_event_id is None:
            return None
        return self.event_by_id(self.latest_commitment_event_id)

    def strongest_commitment(self) -> Optional[SemanticEvent]:
        if self.strongest_commitment_event_id is None:
            return None
        return self.event_by_id(self.strongest_commitment_event_id)

    def latest_completion(self) -> Optional[SemanticEvent]:
        if self.latest_completion_event_id is None:
            return None
        return self.event_by_id(self.latest_completion_event_id)

    def to_dict(self) -> dict:
        return {
            "events": [e.to_dict() for e in self.events],
            "channel_states": {
                k: {
                    "channel": cs.channel,
                    "customer_committed": cs.customer_committed,
                    "customer_completed": cs.customer_completed,
                    "customer_refused": cs.customer_refused,
                    "agent_mentioned": cs.agent_mentioned,
                    "latest_commitment_turn": cs.latest_commitment_turn,
                    "latest_completion_turn": cs.latest_completion_turn,
                    "latest_refusal_turn": cs.latest_refusal_turn,
                    "strongest_strength": cs.strongest_strength.value,
                    "evidence_event_ids": list(cs.evidence_event_ids),
                }
                for k, cs in self.channel_states.items()
            },
            "si_ecs_state": {
                "active_mentioned": self.si_ecs_state.active_mentioned,
                "fund_available": self.si_ecs_state.fund_available,
                "mandate_mentioned": self.si_ecs_state.mandate_mentioned,
                "bouncing_mentioned": self.si_ecs_state.bouncing_mentioned,
                "deduction_past": self.si_ecs_state.deduction_past,
                "deduction_future": self.si_ecs_state.deduction_future,
                "evidence_event_ids": list(self.si_ecs_state.evidence_event_ids),
            },
            "pickup_state": {
                "offered": self.pickup_state.offered,
                "accepted": self.pickup_state.accepted,
                "address_exchanged": self.pickup_state.address_exchanged,
                "offer_event_ids": list(self.pickup_state.offer_event_ids),
                "accept_event_ids": list(self.pickup_state.accept_event_ids),
                "address_event_ids": list(self.pickup_state.address_event_ids),
            },
            "refused_channels": list(self.refused_channels),
            "latest_commitment_event_id": self.latest_commitment_event_id,
            "strongest_commitment_event_id": self.strongest_commitment_event_id,
            "latest_completion_event_id": self.latest_completion_event_id,
            "conflicts": [
                {
                    "kind": c.kind.value,
                    "event_ids": list(c.event_ids),
                    "note": c.note,
                }
                for c in self.conflicts
            ],
            "temporal_anchors": [
                {
                    "canonical": ta.canonical,
                    "surface": ta.surface,
                    "turn_index": ta.turn_index,
                    "direction": ta.direction,
                }
                for ta in self.temporal_anchors
            ],
        }


# ---------------------------------------------------------------------------
# Canonical-name catalogues consumed by extractor / resolver
# ---------------------------------------------------------------------------

# Channels we accept on the channel attribute. Keeping this explicit
# means Phase 4 can iterate without surprise channels appearing.
KNOWN_CHANNELS: Tuple[str, ...] = (
    "CHANNEL.BANK_CUSTOMER",
    "CHANNEL.BRANCH_GC",
    "CHANNEL.ADVISOR_OWN",
    "CHANNEL.ONLINE_LINK",
    "CHANNEL.ONLINE_APP",
    "CHANNEL.ONLINE_UPI",
    "CHANNEL.ONLINE_NETBANKING",
    "CHANNEL.ONLINE_CARD",
    "CHANNEL.ONLINE_GENERIC",
    "CHANNEL.CASH_OUTLET",
    "CHANNEL.SI_ECS",
    "CHANNEL.PICKUP",
    "CHANNEL.GCLI_REP_OTHER",
    "CHANNEL.OTHER_TOUCHPOINT",
)

# Canonicals whose mere presence signals customer's own bank, even
# without the literal "बैंक" word — named brands like "Saraswat", "SBI"
# canonicalise to BANK_NAME and should be treated as bank-channel context.
BANK_NAME_CANONICALS: Tuple[str, ...] = ("BANK_NAME",)

# Past-perfective + present-perfect verb canonicals — payment claim
# evidence when they co-occur with a payment context (channel / premium
# noun / company name).
PAST_PAYMENT_VERB_CANONICALS: Tuple[str, ...] = (
    "DO.PAST.PERFECTIVE",
    "DO.PRESENT_PERFECT",
    "GIVE.PAST.PERFECTIVE",
    "GIVE.PRESENT_PERFECT",
    "GIVE.PAST",
    "SUBMIT.PAST.PERFECTIVE",
    "DEPOSIT.PAST.PERFECTIVE",
    "FILL.PAST.PERFECTIVE",
    "PAID.PAST.PERFECTIVE",
    "DEDUCTED.PAST.PERFECTIVE",
    "COMPLETE.PAST.PERFECTIVE",
    # HAPPENED.PAST is too generic on its own; included with a stronger
    # context requirement in the extractor.
    "HAPPENED.PAST.PERFECTIVE",
)

# Future commitment verbs.
FUTURE_PAYMENT_VERB_CANONICALS: Tuple[str, ...] = (
    "DO.FUTURE.FIRST_PERSON",
    "DO.FUTURE.PLURAL",
    "DO.FUTURE.IMMEDIATE",
    "GIVE.FUTURE",
    "DEPOSIT.FUTURE.FIRST_PERSON",
    "DEPOSIT.FUTURE.PLURAL",
    "SUBMIT.FUTURE",
    "FILL.FUTURE",
    "PAID.FUTURE",
    "DEDUCT.FUTURE",
    "COMPLETE.FUTURE",
    "WILL_HAPPEN.FUTURE",
)

# Weaker-than-future commitments.
WEAK_FUTURE_VERB_CANONICALS: Tuple[str, ...] = (
    "ATTEMPT.FUTURE",
    "LOOK_INTO.FUTURE",
    "INTEND.SUBJUNCTIVE",
)

# Proxy / advisor future verbs that imply actor=ADVISOR.
ADVISOR_PROXY_VERB_CANONICALS: Tuple[str, ...] = (
    "CALL.FUTURE",
    "INSTRUCT.FUTURE",
    "FETCH.FUTURE",
)

PROXY_HABITUAL_CANONICALS: Tuple[str, ...] = ("FETCH.HABITUAL",)

# Customer-side pickup acceptance imperatives.
PICKUP_ACCEPT_CANONICALS: Tuple[str, ...] = ("SEND_SOMEONE.IMPERATIVE",)
