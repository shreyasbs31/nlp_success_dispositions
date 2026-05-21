"""disposition_models — schemas, catalogue, and the mapping table.

This module contains **no logic** beyond data construction. It defines:

  * ``DispositionCode`` — the 15-code closed set.
  * ``DISPOSITION_CATALOG`` — code → human-readable name.
  * ``MappingRule`` — one row of the declarative mapping table.
  * ``MAPPING_RULES`` — the table itself; readable by a domain expert.
  * ``DispositionCandidate`` — a candidate decision derived from one
    or more events.
  * ``ConfidenceBreakdown`` — interpretable additive confidence model.
  * ``AmbiguityFlag`` / ``AmbiguityKind`` — explicit uncertainty.
  * ``DecisionStep`` / ``DecisionTrace`` — explainability trail.
  * ``FinalDispositionDecision`` — the engine's output object.

Design notes
------------
1. Everything is frozen and JSON-serialisable. Decisions are
   immutable records — recompute, never mutate.
2. The mapping table is one tuple of ``MappingRule`` objects. Adding
   a disposition or a channel means editing this table — no logic in
   any other module needs to change.
3. The catalogue is a constant. Phase 4 does **not** consult filename
   labels or external metadata; it maps state to dispositions on its
   own logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from ..semantics.event_models import Actor, Aspect, EventType, SemanticEvent


# ---------------------------------------------------------------------------
# The 15 SUCCESS disposition codes
# ---------------------------------------------------------------------------


class DispositionCode(str, Enum):
    """Closed set of SUCCESS dispositions handled by this engine."""

    # Submitted family — payment ALREADY happened.
    SUBMITTED_TO_ADVISOR = "0011"
    SUBMITTED_TO_GC_BRANCH = "0012"
    SUBMITTED_VIA_BANK = "0013"
    SUBMITTED_VIA_ONLINE = "0014"
    SUBMITTED_VIA_CASH_OUTLETS = "0015"
    SUBMITTED_TO_GCLI_REP = "0016"
    SUBMITTED_VIA_OTHER_TOUCHPOINTS = "0017"
    SUBMITTED_VIA_SI_ECS = "0018"

    # Assured-to-pay family — future commitment.
    REQUEST_FOR_PICKUP = "0021"
    ASSURED_TO_PAY_TO_ADVISOR = "0022"
    ASSURED_TO_PAY_AT_GC_BRANCH = "0023"
    ASSURED_TO_PAY_AT_BANK = "0024"
    ASSURED_TO_PAY_VIA_ONLINE = "0025"
    ASSURED_TO_PAY_VIA_CASH_OUTLETS = "0026"
    ASSURED_TO_PAY_VIA_SI_ECS = "0029"


# Code → human-readable name. Order matches catalogue documentation.
DISPOSITION_CATALOG: Dict[str, str] = {
    "0011": "Submitted To Advisor",
    "0012": "Submitted To GC Branch",
    "0013": "Submitted Via Bank",
    "0014": "Submitted Via Online",
    "0015": "Submitted Via Cash Outlets",
    "0016": "Submitted To GCLI Representative",
    "0017": "Submitted Via Other Touchpoints",
    "0018": "Submitted via SI-ECS",
    "0021": "Request for Pick Up",
    "0022": "Assured to pay to Advisor",
    "0023": "Assured to pay at GC Branch",
    "0024": "Assured to pay at Bank",
    "0025": "Assured to pay via Online",
    "0026": "Assured to pay via Cash Outlets",
    "0029": "Assured to pay via SI-ECS",
}

DISPOSITION_CODES: Tuple[str, ...] = tuple(DISPOSITION_CATALOG.keys())


def disposition_name(code: str) -> str:
    """Lookup helper used by candidates and the decision object."""
    return DISPOSITION_CATALOG.get(code, "<unknown>")


SUBMITTED_FAMILY: Tuple[str, ...] = (
    "0011", "0012", "0013", "0014", "0015", "0016", "0017", "0018",
)
ASSURED_FAMILY: Tuple[str, ...] = (
    "0021", "0022", "0023", "0024", "0025", "0026", "0029",
)


def disposition_group(code: str) -> str:
    """Return the integration-friendly disposition group label."""
    if code in SUBMITTED_FAMILY:
        return "payment_submitted"
    if code in ASSURED_FAMILY:
        return "assured_to_pay"
    return "unknown"


# ---------------------------------------------------------------------------
# The declarative mapping table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MappingRule:
    """A single declarative row mapping an event pattern to a disposition.

    Multiple rules can match the same event; the mapper iterates rules
    in order and uses the first match. Channels are a tuple so a
    family of related canonicals (all the ONLINE_* sub-channels)
    collapses to one rule.

    ``actor=None`` means "any actor". ``aspect=None`` means "aspect not
    used by this rule" (e.g. PICKUP_ACCEPT events).
    """

    code: str
    event_type: EventType
    channels: Tuple[str, ...]
    aspect: Optional[Aspect] = None
    actor: Optional[Actor] = None
    notes: str = ""


# All ONLINE_* sub-channels collapse to a single "online" family for
# disposition mapping purposes.
_ONLINE_CHANNELS: Tuple[str, ...] = (
    "CHANNEL.ONLINE_LINK",
    "CHANNEL.ONLINE_APP",
    "CHANNEL.ONLINE_UPI",
    "CHANNEL.ONLINE_NETBANKING",
    "CHANNEL.ONLINE_CARD",
    "CHANNEL.ONLINE_GENERIC",
)


# The table. Submitted (PAST) rules come before Assured (FUTURE) rules
# so that aspect dominance is also encoded in iteration order.
MAPPING_RULES: Tuple[MappingRule, ...] = (
    # ----- Submitted family (PAST) ------------------------------------
    MappingRule(
        code="0011",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.ADVISOR_OWN",),
        aspect=Aspect.PAST,
        actor=Actor.ADVISOR,
        notes="Customer paid to own advisor.",
    ),
    MappingRule(
        code="0012",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.BRANCH_GC",),
        aspect=Aspect.PAST,
        notes="Customer paid in person at a GC branch.",
    ),
    MappingRule(
        code="0013",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.BANK_CUSTOMER",),
        aspect=Aspect.PAST,
        notes="Customer deposited at own bank.",
    ),
    MappingRule(
        code="0014",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=_ONLINE_CHANNELS,
        aspect=Aspect.PAST,
        notes="Customer paid online.",
    ),
    MappingRule(
        code="0015",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.CASH_OUTLET",),
        aspect=Aspect.PAST,
        notes="Customer paid at an authorised cash outlet.",
    ),
    MappingRule(
        code="0016",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.GCLI_REP_OTHER",),
        aspect=Aspect.PAST,
        actor=Actor.GCLI_REP,
        notes="Customer handed payment to a GCLI rep other than own advisor.",
    ),
    MappingRule(
        code="0017",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.OTHER_TOUCHPOINT",),
        aspect=Aspect.PAST,
        notes="Customer paid through another authorised touchpoint.",
    ),
    MappingRule(
        code="0018",
        event_type=EventType.PAYMENT_COMPLETED,
        channels=("CHANNEL.SI_ECS",),
        aspect=Aspect.PAST,
        notes="Customer's SI/ECS auto-debit already deducted.",
    ),

    # ----- Assured-to-pay family (FUTURE) -----------------------------
    MappingRule(
        code="0021",
        event_type=EventType.PICKUP_ACCEPT,
        channels=("CHANNEL.PICKUP",),
        notes="Customer accepted a GCLI pickup offer.",
    ),
    MappingRule(
        code="0022",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=("CHANNEL.ADVISOR_OWN",),
        aspect=Aspect.FUTURE,
        actor=Actor.ADVISOR,
        notes="Customer will pay via own advisor.",
    ),
    MappingRule(
        code="0023",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=("CHANNEL.BRANCH_GC",),
        aspect=Aspect.FUTURE,
        notes="Customer will visit GC branch.",
    ),
    MappingRule(
        code="0024",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=("CHANNEL.BANK_CUSTOMER",),
        aspect=Aspect.FUTURE,
        notes="Customer will pay through own bank.",
    ),
    MappingRule(
        code="0025",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=_ONLINE_CHANNELS,
        aspect=Aspect.FUTURE,
        notes="Customer will pay online.",
    ),
    MappingRule(
        code="0025",
        event_type=EventType.SOFT_COMMITMENT,
        channels=_ONLINE_CHANNELS,
        aspect=Aspect.FUTURE,
        notes="Passive online commitment (customer affirmed agent link).",
    ),
    MappingRule(
        code="0026",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=("CHANNEL.CASH_OUTLET",),
        aspect=Aspect.FUTURE,
        notes="Customer will pay at an authorised cash outlet.",
    ),
    MappingRule(
        code="0029",
        event_type=EventType.PAYMENT_COMMITMENT,
        channels=("CHANNEL.SI_ECS",),
        aspect=Aspect.FUTURE,
        notes="Customer will maintain balance for SI/ECS auto-debit.",
    ),
)


def _build_channels_by_code() -> Dict[str, Tuple[str, ...]]:
    by_code: Dict[str, List[str]] = {code: [] for code in DISPOSITION_CODES}
    for rule in MAPPING_RULES:
        for channel in rule.channels:
            if channel not in by_code[rule.code]:
                by_code[rule.code].append(channel)
    return {code: tuple(channels) for code, channels in by_code.items()}


CHANNELS_BY_CODE: Dict[str, Tuple[str, ...]] = _build_channels_by_code()


# ---------------------------------------------------------------------------
# Candidate / decision schemas
# ---------------------------------------------------------------------------


class AmbiguityKind(str, Enum):
    UNRESOLVED_CHANNEL = "unresolved_channel"
    PASSIVE_COMMITMENT_ONLY = "passive_commitment_only"
    WEAK_EVIDENCE_ONLY = "weak_evidence_only"
    CHANNEL_SWITCH_DETECTED = "channel_switch_detected"
    TENSE_AMBIGUOUS = "tense_ambiguous"
    NO_CUSTOMER_COMMITMENT = "no_customer_commitment"
    NO_PAYMENT_EVIDENCE = "no_payment_evidence"
    REFUSAL_THEN_COMMITMENT = "refusal_then_commitment"
    COMMITMENT_THEN_REFUSAL = "commitment_then_refusal"
    PAST_AND_FUTURE_BOTH = "past_and_future_both"
    SI_ECS_INFERRED = "si_ecs_inferred_from_state"
    DEFAULTED_TO_OTHER_TOUCHPOINTS = "defaulted_to_other_touchpoints"


@dataclass(frozen=True)
class AmbiguityFlag:
    """One explicit uncertainty record."""

    kind: AmbiguityKind
    note: str = ""


@dataclass(frozen=True)
class ConfidenceAdjustment:
    """One additive adjustment with a human-readable reason."""

    delta: float
    reason: str


@dataclass(frozen=True)
class ConfidenceBreakdown:
    """The full additive confidence trail.

    ``score`` is the final value after applying every adjustment and
    clamping to ``[min_floor, max_ceiling]``."""

    base: float
    adjustments: Tuple[ConfidenceAdjustment, ...]
    score: float
    min_floor: float = 0.10
    max_ceiling: float = 0.99


@dataclass(frozen=True)
class DispositionCandidate:
    """One candidate disposition with its supporting evidence + score.

    Multiple candidates may be generated per call (e.g. an Assured-Bank
    and an Assured-Online competing for the winner). The decision
    engine picks the highest-confidence candidate as the winner; the
    rest stay in the decision object as alternatives.
    """

    code: str
    name: str
    family: str                                       # "SUBMITTED" / "ASSURED"
    supporting_event_ids: Tuple[int, ...]
    supporting_channels: Tuple[str, ...]
    rule_notes: str
    reasoning: Tuple[str, ...]
    confidence: ConfidenceBreakdown
    rejection_reason: str = ""                        # filled if this lost
    is_winner: bool = False
    rank: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "label": self.name,
            "family": self.family,
            "group": disposition_group(self.code),
            "rank": self.rank,
            "supporting_event_ids": list(self.supporting_event_ids),
            "supporting_channels": list(self.supporting_channels),
            "rule_notes": self.rule_notes,
            "reasoning": list(self.reasoning),
            "confidence": {
                "base": self.confidence.base,
                "adjustments": [
                    {"delta": a.delta, "reason": a.reason}
                    for a in self.confidence.adjustments
                ],
                "score": self.confidence.score,
            },
            "rejection_reason": self.rejection_reason,
            "is_winner": self.is_winner,
        }


@dataclass(frozen=True)
class DecisionStep:
    """One step in the decision trace.

    ``kind`` is a coarse category and ``detail`` is the human-readable
    explanation. ``event_ids`` references the events that contributed
    to this step."""

    kind: str
    detail: str
    event_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class DecisionTrace:
    steps: Tuple[DecisionStep, ...]

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "kind": s.kind,
                    "detail": s.detail,
                    "event_ids": list(s.event_ids),
                }
                for s in self.steps
            ]
        }


@dataclass(frozen=True)
class FinalDispositionDecision:
    """The engine's top-level immutable output."""

    disposition_code: str
    disposition_name: str
    confidence: float
    candidates: Tuple[DispositionCandidate, ...]
    decision_trace: DecisionTrace
    ambiguity_flags: Tuple[AmbiguityFlag, ...]
    winner: DispositionCandidate
    top_candidates: Tuple[DispositionCandidate, ...] = ()
    all_scores: Tuple[DispositionCandidate, ...] = ()
    top_k: int = 1
    min_score_threshold: float = 0.0

    @property
    def is_low_confidence(self) -> bool:
        return self.confidence < 0.50

    @property
    def has_ambiguity(self) -> bool:
        return bool(self.ambiguity_flags)

    def to_dict(self) -> dict:
        all_scores = self.all_scores or self.candidates
        top_candidates = self.top_candidates or self.candidates[: self.top_k]
        passed = [
            c for c in all_scores if c.confidence.score >= self.min_score_threshold
        ]
        returned_codes = {c.code for c in top_candidates}
        return {
            "disposition_code": self.disposition_code,
            "disposition_name": self.disposition_name,
            "confidence": self.confidence,
            "is_low_confidence": self.is_low_confidence,
            "candidates": [c.to_dict() for c in self.candidates],
            "top_candidates": [c.to_dict() for c in top_candidates],
            "all_scores": [c.to_dict() for c in all_scores],
            "top_k": self.top_k,
            "min_score_threshold": self.min_score_threshold,
            "summary": {
                "total_scored": len(all_scores),
                "min_score_threshold": self.min_score_threshold,
                "max_candidates": self.top_k,
                "passed_min_threshold": len(passed),
                "returned_candidates": len(top_candidates),
                "dropped_codes": [
                    c.code for c in all_scores if c.code not in returned_codes
                ],
            },
            "decision_trace": self.decision_trace.to_dict(),
            "ambiguity_flags": [
                {"kind": f.kind.value, "note": f.note}
                for f in self.ambiguity_flags
            ],
        }


# ---------------------------------------------------------------------------
# Tunable constants — kept here so a domain expert can find them quickly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StrengthBase:
    STRONG: float = 0.85
    MEDIUM: float = 0.70
    WEAK: float = 0.55
    VERY_WEAK: float = 0.35


STRENGTH_BASE = _StrengthBase()


@dataclass(frozen=True)
class _ConfidenceTuning:
    """All numeric knobs in one place.

    Adjusting any value here will propagate to every candidate's
    confidence breakdown with a documented reason in the trace.
    """

    # Bonuses
    explicit_channel_in_turn: float = 0.05
    explicit_time_anchor: float = 0.05
    customer_originated: float = 0.05
    multiple_evidence: float = 0.03

    # Penalties (negative deltas applied at scoring time)
    conflict_channel_switch: float = -0.10
    conflict_commitment_then_refusal: float = -0.15
    conflict_refusal_then_commitment: float = -0.05
    conflict_past_and_future: float = -0.10
    conflict_tense_ambiguous: float = -0.05
    inherited_channel_from_agent: float = -0.05
    unresolved_channel: float = -0.15
    passive_commitment: float = -0.05
    si_ecs_state_only_inferred: float = -0.05
    defaulted_to_fallback: float = -0.30


CONFIDENCE_TUNING = _ConfidenceTuning()


@dataclass(frozen=True)
class _PriorTuning:
    """All numeric knobs for derived-prior scores on uncovered codes."""

    active_family_base: float = 0.30
    inactive_family_base: float = 0.08
    channel_mentioned: float = 0.10
    opposite_aspect_channel_evidence: float = 0.05
    customer_refused_channel: float = -0.20
    advisor_actor_match: float = 0.08
    advisor_actor_mismatch: float = -0.08
    gcli_rep_actor_match: float = 0.08
    gcli_rep_actor_mismatch: float = -0.08
    si_ecs_past_signal: float = 0.20
    si_ecs_future_signal: float = 0.20
    si_ecs_fund_available: float = 0.10
    si_ecs_active_mentioned: float = 0.06
    si_ecs_bouncing_mentioned: float = -0.12
    pickup_offered: float = 0.04
    pickup_address_exchanged: float = 0.10
    pickup_not_accepted: float = -0.08
    min_floor: float = 0.05
    max_ceiling: float = 0.50


PRIOR_TUNING = _PriorTuning()


def family_for_code(code: str) -> str:
    """Return 'SUBMITTED' or 'ASSURED' for a given disposition code."""
    if code in SUBMITTED_FAMILY:
        return "SUBMITTED"
    if code in ASSURED_FAMILY:
        return "ASSURED"
    return "UNKNOWN"


def find_mapping_rule(
    event: SemanticEvent,
) -> Optional[MappingRule]:
    """Walk MAPPING_RULES in order and return the first match for the
    given event, or ``None`` if no rule applies.

    A rule matches when:
      * ``event.event_type == rule.event_type``
      * ``event.channel in rule.channels``  (or rule.channels is empty)
      * ``rule.aspect is None or event.aspect == rule.aspect``
      * ``rule.actor is None or event.actor == rule.actor``
    """
    for rule in MAPPING_RULES:
        if event.event_type != rule.event_type:
            continue
        if rule.channels and event.channel not in rule.channels:
            continue
        if rule.aspect is not None and event.aspect != rule.aspect:
            continue
        if rule.actor is not None and event.actor != rule.actor:
            continue
        return rule
    return None
