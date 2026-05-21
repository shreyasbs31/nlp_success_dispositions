"""confidence_engine — interpretable additive confidence scoring.

Every candidate disposition gets a ``ConfidenceBreakdown``:

  * a **base score** derived from the deciding event's ``Strength`` (or
    an explicit base for SI-ECS-state-derived candidates).
  * a series of **adjustments**, each with a numeric delta and a
    human-readable reason.
  * a **final score**, clamped to ``[min_floor, max_ceiling]``.

The model is intentionally NOT ML-based: every contribution is a
documented number from ``CONFIDENCE_TUNING`` in ``disposition_models``.
Anyone can audit the score by reading the breakdown — no opaque
probability comes out of nowhere.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from ..semantics.dialog_state import build_dialog_state  # noqa: F401  (re-export convenience)
from .disposition_models import (
    CONFIDENCE_TUNING,
    ConfidenceAdjustment,
    ConfidenceBreakdown,
    STRENGTH_BASE,
)
from ..semantics.event_models import (
    Conflict,
    ConflictKind,
    DialogState,
    EventType,
    SemanticEvent,
    Strength,
)
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Base scoring
# ---------------------------------------------------------------------------


def base_score_for_strength(strength: Strength) -> float:
    if strength == Strength.STRONG:
        return STRENGTH_BASE.STRONG
    if strength == Strength.MEDIUM:
        return STRENGTH_BASE.MEDIUM
    if strength == Strength.WEAK:
        return STRENGTH_BASE.WEAK
    return STRENGTH_BASE.VERY_WEAK


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def score_event_candidate(
    deciding_event: SemanticEvent,
    state: DialogState,
    *,
    inherited_channel_from_agent: bool = False,
    is_passive: bool = False,
    extra_adjustments: Optional[Iterable[ConfidenceAdjustment]] = None,
) -> ConfidenceBreakdown:
    """Score a candidate that derives from a specific decisive event.

    Parameters
    ----------
    deciding_event:
        The event that the candidate's reasoning hinges on (typically
        ``state.strongest_commitment()``, ``state.latest_completion()``,
        or a ``PICKUP_ACCEPT``).
    state:
        Full dialog state — used to look up conflicts that involve the
        deciding event.
    inherited_channel_from_agent:
        True when the deciding event's channel was resolved by walking
        back to an agent prompt (rather than an explicit in-turn
        customer channel mention).
    is_passive:
        True when this candidate comes from a passive commitment
        (``SOFT_COMMITMENT`` event derived from an affirmation).
    extra_adjustments:
        Any additional adjustments the mapper / decision engine wants
        to apply (e.g. a ``defaulted_to_fallback`` penalty).
    """
    adjustments: List[ConfidenceAdjustment] = []
    base = base_score_for_strength(deciding_event.strength)

    # --- Bonuses --------------------------------------------------------
    if deciding_event.speaker_role == SpeakerRole.CUSTOMER:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.customer_originated,
                reason="Customer-originated event.",
            )
        )

    if deciding_event.time_anchor is not None:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.explicit_time_anchor,
                reason=(
                    f"Explicit time anchor "
                    f"({deciding_event.time_anchor.canonical})."
                ),
            )
        )

    if deciding_event.channel is not None and not inherited_channel_from_agent:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.explicit_channel_in_turn,
                reason=(
                    f"Channel resolved without agent fallback "
                    f"({deciding_event.channel})."
                ),
            )
        )

    if len(deciding_event.evidence) >= 3:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.multiple_evidence,
                reason=(
                    f"{len(deciding_event.evidence)} pieces of evidence."
                ),
            )
        )

    # --- Penalties ------------------------------------------------------
    if deciding_event.channel is None:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.unresolved_channel,
                reason="Channel unresolved on deciding event.",
            )
        )

    if inherited_channel_from_agent:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.inherited_channel_from_agent,
                reason="Channel inherited from a prior agent prompt.",
            )
        )

    if is_passive:
        adjustments.append(
            ConfidenceAdjustment(
                delta=CONFIDENCE_TUNING.passive_commitment,
                reason="Passive commitment (no customer-side future verb).",
            )
        )

    # Per-conflict penalties — only apply when the conflict's event_ids
    # include the deciding event.
    for c in state.conflicts:
        penalty = _conflict_penalty_for_event(c, deciding_event)
        if penalty is not None:
            delta, reason = penalty
            adjustments.append(
                ConfidenceAdjustment(delta=delta, reason=reason)
            )

    if extra_adjustments:
        adjustments.extend(extra_adjustments)

    score = base + sum(a.delta for a in adjustments)
    score = round(_clamp(score, 0.10, 0.99), 6)
    return ConfidenceBreakdown(
        base=base, adjustments=tuple(adjustments), score=score
    )


def score_state_inferred_candidate(
    base: float,
    state: DialogState,
    *,
    reason_for_base: str,
    extra_adjustments: Optional[Iterable[ConfidenceAdjustment]] = None,
) -> ConfidenceBreakdown:
    """Score a candidate that has no single deciding event (e.g. a
    SI-ECS-state-based candidate built from ``dialog_state.si_ecs_state``
    when no specific commitment event was emitted)."""
    adjustments: List[ConfidenceAdjustment] = [
        ConfidenceAdjustment(
            delta=CONFIDENCE_TUNING.si_ecs_state_only_inferred,
            reason=reason_for_base,
        )
    ]
    if extra_adjustments:
        adjustments.extend(extra_adjustments)
    score = base + sum(a.delta for a in adjustments)
    score = round(_clamp(score, 0.10, 0.99), 6)
    return ConfidenceBreakdown(
        base=base, adjustments=tuple(adjustments), score=score
    )


def score_fallback_candidate(
    base: float, reason: str
) -> ConfidenceBreakdown:
    """Score the no-evidence fallback candidate (0017 Other Touchpoints)."""
    adjustments = (
        ConfidenceAdjustment(
            delta=CONFIDENCE_TUNING.defaulted_to_fallback,
            reason=reason,
        ),
    )
    score = base + sum(a.delta for a in adjustments)
    score = round(_clamp(score, 0.10, 0.99), 6)
    return ConfidenceBreakdown(
        base=base, adjustments=adjustments, score=score
    )


# ---------------------------------------------------------------------------
# Conflict → penalty mapping
# ---------------------------------------------------------------------------


def _conflict_penalty_for_event(
    conflict: Conflict, event: SemanticEvent
) -> Optional[Tuple[float, str]]:
    """If the given conflict involves the deciding event, return a
    (delta, reason) penalty pair. Otherwise return None.

    Some conflict kinds penalise *any* candidate built from any event
    involved; others penalise specifically the deciding event."""
    if event.event_id not in conflict.event_ids:
        return None

    if conflict.kind == ConflictKind.CHANNEL_SWITCH:
        return (
            CONFIDENCE_TUNING.conflict_channel_switch,
            "Channel-switch conflict involving this event.",
        )
    if conflict.kind == ConflictKind.COMMITMENT_THEN_REFUSAL:
        return (
            CONFIDENCE_TUNING.conflict_commitment_then_refusal,
            "Customer committed then refused on the same channel.",
        )
    if conflict.kind == ConflictKind.REFUSAL_THEN_COMMITMENT:
        return (
            CONFIDENCE_TUNING.conflict_refusal_then_commitment,
            "Customer refused then committed on the same channel.",
        )
    if conflict.kind == ConflictKind.PAST_AND_FUTURE_BOTH:
        return (
            CONFIDENCE_TUNING.conflict_past_and_future,
            "Customer claims both completion AND commitment for this channel.",
        )
    if conflict.kind == ConflictKind.TENSE_AMBIGUOUS:
        return (
            CONFIDENCE_TUNING.conflict_tense_ambiguous,
            "Time anchor was ambiguous on this event.",
        )
    # PICKUP_OFFER_NOT_ACCEPTED does not penalise any event directly;
    # the unaccepted-offer simply prevents a 0021 candidate from being
    # emitted at all.
    return None


# ---------------------------------------------------------------------------
# Heuristic detector: did this candidate's channel come from a customer
# event in the same turn, or via agent-channel inheritance?
# ---------------------------------------------------------------------------


def channel_came_from_agent_inheritance(event: SemanticEvent) -> bool:
    """Quick check on whether the deciding event's channel was inherited.

    The extractor writes a ``notes`` field on commitment / completion
    events that indicates how the channel was resolved. We use it as
    the single source of truth so the confidence engine doesn't have
    to re-walk the transcript."""
    return "inherited (weakly) from prior agent turn" in event.notes


def event_is_passive(event: SemanticEvent) -> bool:
    """``SOFT_COMMITMENT`` events emitted from a bare AFFIRM are passive."""
    return (
        event.event_type == EventType.SOFT_COMMITMENT
        and "Passive commitment" in event.notes
    )
