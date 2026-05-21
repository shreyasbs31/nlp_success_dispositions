"""disposition_mapper — DialogState → List[DispositionCandidate].

This is the **policy** layer. It walks ``DialogState`` and emits one
or more candidate dispositions, each backed by:

  * the deciding event(s)
  * the mapping rule that matched
  * an interpretable confidence breakdown
  * a short reasoning trail

The mapper never picks a winner — that's the decision engine's job.

Order of candidate emission
---------------------------
The mapper emits candidates in priority-friendly order so the
decision engine can apply tie-breakers:

  1. Past completions  (Submitted family)
  2. Pickup acceptances  (0021)
  3. SI-ECS state-derived completions  (0018)
  4. Strongest future commitment        (Assured family)
  5. SI-ECS state-derived commitments   (0029)
  6. Unresolved-channel fallback         (0017)

Order is not strict — every candidate carries its own confidence
score. The decision engine ranks on confidence.

Recency note
------------
The mapper used to emit a separate "latest commitment" candidate
when ``latest_commitment`` and ``strongest_commitment`` lived on
different channels. That has been removed: ``strongest_commitment``
is now the sole commitment driver. Channel switches still surface
as CHANNEL_SWITCH conflicts and reduce confidence, but the strongest
customer commitment is what the disposition tracks.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .confidence_engine import (
    channel_came_from_agent_inheritance,
    event_is_passive,
    score_event_candidate,
    score_fallback_candidate,
    score_state_inferred_candidate,
)
from .disposition_models import (
    DispositionCandidate,
    MappingRule,
    disposition_name,
    family_for_code,
    find_mapping_rule,
)
from ..semantics.event_models import (
    Aspect,
    DialogState,
    EventType,
    SemanticEvent,
    Strength,
)
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_candidates(state: DialogState) -> Tuple[DispositionCandidate, ...]:
    """Walk the dialog state and emit all plausible disposition candidates.

    The list is intentionally over-generative: the decision engine
    ranks by confidence and picks one winner. Candidates with the same
    disposition code are merged — the higher-confidence one wins, and
    the loser's supporting event IDs are folded in so the evidence
    trail remains complete."""
    candidates: List[DispositionCandidate] = []

    candidates.extend(_completion_candidates(state))
    candidates.extend(_pickup_candidates(state))
    candidates.extend(_si_ecs_state_completion_candidates(state, candidates))
    candidates.extend(_commitment_candidates(state, candidates))
    candidates.extend(_si_ecs_state_commitment_candidates(state, candidates))

    if not candidates:
        candidates.append(_fallback_candidate(state))

    return _dedupe_by_code(candidates)


def _dedupe_by_code(
    candidates: List[DispositionCandidate],
) -> Tuple[DispositionCandidate, ...]:
    """Collapse same-code candidates into one, keeping the highest
    confidence and union'ing the supporting event IDs / channels /
    reasoning."""
    by_code: dict = {}
    order: List[str] = []
    for c in candidates:
        if c.code not in by_code:
            by_code[c.code] = c
            order.append(c.code)
            continue
        existing = by_code[c.code]
        if c.confidence.score > existing.confidence.score:
            primary, secondary = c, existing
        else:
            primary, secondary = existing, c
        merged_event_ids = tuple(
            list(primary.supporting_event_ids)
            + [
                eid
                for eid in secondary.supporting_event_ids
                if eid not in primary.supporting_event_ids
            ]
        )
        merged_channels = tuple(
            list(primary.supporting_channels)
            + [
                ch
                for ch in secondary.supporting_channels
                if ch not in primary.supporting_channels
            ]
        )
        merged_reasoning = tuple(
            list(primary.reasoning)
            + [
                f"(also supported by event #{eid})"
                for eid in secondary.supporting_event_ids
                if eid not in primary.supporting_event_ids
            ]
        )
        by_code[c.code] = DispositionCandidate(
            code=primary.code,
            name=primary.name,
            family=primary.family,
            supporting_event_ids=merged_event_ids,
            supporting_channels=merged_channels,
            rule_notes=primary.rule_notes,
            reasoning=merged_reasoning,
            confidence=primary.confidence,
        )
    return tuple(by_code[code] for code in order)


# ---------------------------------------------------------------------------
# Past completion candidates (Submitted family)
# ---------------------------------------------------------------------------


def _completion_candidates(state: DialogState) -> List[DispositionCandidate]:
    out: List[DispositionCandidate] = []
    for ev in state.events_by_type(EventType.PAYMENT_COMPLETED):
        if ev.speaker_role != SpeakerRole.CUSTOMER:
            continue
        rule = find_mapping_rule(ev)
        if rule is None:
            # Unresolved channel — defer to fallback handling later.
            continue
        out.append(_build_candidate(rule, ev, state, reasoning_prefix="Past completion."))
    return out


# ---------------------------------------------------------------------------
# Pickup flow
# ---------------------------------------------------------------------------


def _pickup_candidates(state: DialogState) -> List[DispositionCandidate]:
    """Pickup is special: a PICKUP_ACCEPT event maps to 0021 directly.

    A PICKUP_OFFER without an accept is NOT a candidate — the dialog
    state already records the unaccepted-offer conflict; the pickup
    candidate only fires on acceptance.
    """
    out: List[DispositionCandidate] = []
    for ev in state.events_by_type(EventType.PICKUP_ACCEPT):
        rule = find_mapping_rule(ev)
        if rule is None:
            continue
        out.append(
            _build_candidate(
                rule,
                ev,
                state,
                reasoning_prefix="Pickup accepted by customer.",
            )
        )
    return out


# ---------------------------------------------------------------------------
# SI-ECS state-derived completion (0018)
# ---------------------------------------------------------------------------


def _si_ecs_state_completion_candidates(
    state: DialogState, prior: List[DispositionCandidate]
) -> List[DispositionCandidate]:
    """Emit a 0018 candidate when SI-ECS deduction past is recorded
    on dialog state but no specific event surfaced as a winner.

    Avoid double-counting: if a 0018 candidate already exists (from
    a PAYMENT_COMPLETED with channel=SI_ECS), skip."""
    if any(c.code == "0018" for c in prior):
        return []
    if not state.si_ecs_state.deduction_past:
        return []

    base = 0.75
    reason = "SI-ECS deduction recorded as past in dialog state."
    conf = score_state_inferred_candidate(base, state, reason_for_base=reason)
    return [
        DispositionCandidate(
            code="0018",
            name=disposition_name("0018"),
            family=family_for_code("0018"),
            supporting_event_ids=state.si_ecs_state.evidence_event_ids,
            supporting_channels=("CHANNEL.SI_ECS",),
            rule_notes="State-derived: deduction_past=True.",
            reasoning=(
                "SI/ECS deduction already happened (state flag).",
                "No explicit PAYMENT_COMPLETED event was emitted but state confirms.",
            ),
            confidence=conf,
        )
    ]


# ---------------------------------------------------------------------------
# Future commitment candidates (Assured family)
# ---------------------------------------------------------------------------


def _commitment_candidates(
    state: DialogState, prior: List[DispositionCandidate]
) -> List[DispositionCandidate]:
    """Emit the candidate for the strongest customer commitment.

    Recency is intentionally not used here. ``latest_commitment``
    is still queryable on ``DialogState`` but does not generate its
    own candidate."""
    out: List[DispositionCandidate] = []

    strongest = state.strongest_commitment()
    if strongest is None:
        return out

    rule = find_mapping_rule(strongest)
    if rule is not None:
        out.append(
            _build_candidate(
                rule,
                strongest,
                state,
                reasoning_prefix="Strongest customer commitment.",
            )
        )
    elif strongest.channel is None:
        out.append(_unresolved_commitment_candidate(strongest, state))

    return out


def _unresolved_commitment_candidate(
    ev: SemanticEvent, state: DialogState
) -> DispositionCandidate:
    """When a future commitment exists but its channel is unresolved,
    map to 0024 (Bank) as the most common default for unresolved-future
    payment intent, with heavy unresolved-channel penalty applied via
    the confidence engine.

    The dialog-state ``channel_states`` is consulted to see if any
    customer-committed channel exists — if so, that's preferred over
    the bare 0024 default."""
    # See if any channel has a customer commitment recorded.
    committed_channels = [
        ch
        for ch, cs in state.channel_states.items()
        if cs.customer_committed
        and cs.strongest_strength != Strength.VERY_WEAK
    ]
    if committed_channels:
        # Pick the most-recently-committed channel.
        committed_channels.sort(
            key=lambda c: state.channel_states[c].latest_commitment_turn,
            reverse=True,
        )
        ch = committed_channels[0]
        # Re-resolve mapping with a synthetic channel.
        synthetic = SemanticEvent(
            event_id=ev.event_id,
            event_type=ev.event_type,
            speaker_role=ev.speaker_role,
            actor=ev.actor,
            source_turn_index=ev.source_turn_index,
            source_text=ev.source_text,
            canonical_tokens_used=ev.canonical_tokens_used,
            aspect=ev.aspect,
            channel=ch,
            time_anchor=ev.time_anchor,
            strength=ev.strength,
            evidence=ev.evidence,
            notes=ev.notes
            + " (channel recovered from dialog_state.channel_states)",
        )
        rule = find_mapping_rule(synthetic)
        if rule is not None:
            return _build_candidate(
                rule,
                synthetic,
                state,
                reasoning_prefix=(
                    "Unresolved channel on deciding event; recovered "
                    "from dialog_state.channel_states."
                ),
                inherited_channel_from_agent=channel_came_from_agent_inheritance(
                    ev
                ),
            )

    # Truly unresolved: fall back to 0024 Bank as the most common
    # SUCCESS default for future intent (the customer DID commit,
    # we just don't know to which channel).
    conf = score_event_candidate(
        ev, state, inherited_channel_from_agent=False, is_passive=False
    )
    return DispositionCandidate(
        code="0024",
        name=disposition_name("0024"),
        family=family_for_code("0024"),
        supporting_event_ids=(ev.event_id,),
        supporting_channels=(),
        rule_notes="Default channel guess for unresolved future intent.",
        reasoning=(
            "Customer committed to a future payment.",
            "Channel could not be resolved from the transcript.",
            "Defaulting to Bank as the most common channel.",
        ),
        confidence=conf,
    )


# ---------------------------------------------------------------------------
# SI-ECS state-derived commitment (0029)
# ---------------------------------------------------------------------------


def _si_ecs_state_commitment_candidates(
    state: DialogState, prior: List[DispositionCandidate]
) -> List[DispositionCandidate]:
    """Emit a 0029 candidate when SI/ECS context suggests the customer
    is relying on the auto-debit going through but no explicit
    SI_ECS commitment event surfaced."""
    if any(c.code == "0029" for c in prior):
        return []
    if state.si_ecs_state.deduction_past:
        # Past dominates future; this would already be 0018.
        return []
    if not (
        state.si_ecs_state.deduction_future
        or state.si_ecs_state.fund_available
        or (
            state.si_ecs_state.active_mentioned
            and not state.si_ecs_state.bouncing_mentioned
        )
    ):
        return []

    if state.si_ecs_state.deduction_future and state.si_ecs_state.fund_available:
        base = 0.70
        reason = "SI/ECS active + fund-available + customer commitment."
    elif state.si_ecs_state.fund_available:
        base = 0.60
        reason = "Customer affirmed fund-available for SI/ECS."
    elif state.si_ecs_state.active_mentioned:
        base = 0.50
        reason = "SI/ECS mandate active, no explicit channel refusal."
    else:
        base = 0.45
        reason = "SI/ECS context inferred from dialog state only."

    conf = score_state_inferred_candidate(base, state, reason_for_base=reason)
    return [
        DispositionCandidate(
            code="0029",
            name=disposition_name("0029"),
            family=family_for_code("0029"),
            supporting_event_ids=state.si_ecs_state.evidence_event_ids,
            supporting_channels=("CHANNEL.SI_ECS",),
            rule_notes="State-derived: SI/ECS fund / mandate signals.",
            reasoning=(reason,),
            confidence=conf,
        )
    ]


# ---------------------------------------------------------------------------
# Fallback (no candidates at all)
# ---------------------------------------------------------------------------


def _fallback_candidate(state: DialogState) -> DispositionCandidate:
    base = 0.45
    conf = score_fallback_candidate(
        base, "No payment-related events were extracted."
    )
    return DispositionCandidate(
        code="0017",
        name=disposition_name("0017"),
        family=family_for_code("0017"),
        supporting_event_ids=(),
        supporting_channels=(),
        rule_notes="No-evidence fallback.",
        reasoning=(
            "No PAYMENT_COMPLETED, PAYMENT_COMMITMENT, PICKUP_ACCEPT, or "
            "SI/ECS signal was found in the dialog state.",
            "Defaulting to '0017 Submitted Via Other Touchpoints' with "
            "very low confidence and a no_payment_evidence flag.",
        ),
        confidence=conf,
    )


# ---------------------------------------------------------------------------
# Candidate builder
# ---------------------------------------------------------------------------


def _build_candidate(
    rule: MappingRule,
    ev: SemanticEvent,
    state: DialogState,
    *,
    reasoning_prefix: str,
    inherited_channel_from_agent: Optional[bool] = None,
) -> DispositionCandidate:
    inherited = (
        inherited_channel_from_agent
        if inherited_channel_from_agent is not None
        else channel_came_from_agent_inheritance(ev)
    )
    passive = event_is_passive(ev)
    conf = score_event_candidate(
        ev,
        state,
        inherited_channel_from_agent=inherited,
        is_passive=passive,
    )
    reasoning: List[str] = [reasoning_prefix]
    if ev.channel:
        reasoning.append(f"Channel: {ev.channel}.")
    if ev.aspect != Aspect.UNRESOLVED:
        reasoning.append(f"Aspect: {ev.aspect.value}.")
    if ev.actor.value != "CUSTOMER" and ev.actor.value != "AGENT":
        reasoning.append(f"Actor: {ev.actor.value}.")
    reasoning.append(f"Strength: {ev.strength.value}.")
    if rule.notes:
        reasoning.append(f"Rule: {rule.notes}")
    if passive:
        reasoning.append("Passive commitment (no customer-side future verb).")
    if inherited:
        reasoning.append("Channel inherited from a prior agent prompt.")

    return DispositionCandidate(
        code=rule.code,
        name=disposition_name(rule.code),
        family=family_for_code(rule.code),
        supporting_event_ids=(ev.event_id,),
        supporting_channels=(ev.channel,) if ev.channel else (),
        rule_notes=rule.notes,
        reasoning=tuple(reasoning),
        confidence=conf,
    )
