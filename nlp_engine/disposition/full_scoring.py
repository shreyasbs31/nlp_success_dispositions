"""full_scoring — ensure every SUCCESS disposition receives a score.

The mapper emits candidates only for dispositions directly triggered by
semantic events. This module fills the remaining catalogue entries with
derived-prior candidates: low, interpretable scores based on partial
family/channel/state compatibility rather than a flat constant.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

from ..preprocessing.speaker_role import SpeakerRole
from ..semantics.event_models import Actor, DialogState, EventType
from .disposition_models import (
    ASSURED_FAMILY,
    CHANNELS_BY_CODE,
    DISPOSITION_CODES,
    PRIOR_TUNING,
    SUBMITTED_FAMILY,
    ConfidenceAdjustment,
    ConfidenceBreakdown,
    DispositionCandidate,
    disposition_name,
    family_for_code,
)


def score_all_dispositions(
    state: DialogState,
    triggered: Tuple[DispositionCandidate, ...],
) -> Tuple[DispositionCandidate, ...]:
    """Return one candidate per SUCCESS code.

    Triggered mapper candidates pass through unchanged. Every uncovered
    disposition receives a derived-prior score that captures partial
    compatibility with the dialog state.
    """
    by_code = {c.code: c for c in triggered}
    out: List[DispositionCandidate] = []
    for code in DISPOSITION_CODES:
        if code in by_code:
            out.append(by_code[code])
        else:
            out.append(_score_uncovered(code, state))
    return tuple(out)


def _score_uncovered(code: str, state: DialogState) -> DispositionCandidate:
    if code in ("0018", "0029"):
        conf = _si_ecs_prior(code, state)
    elif code == "0021":
        conf = _pickup_prior(state)
    else:
        conf = _generic_prior(code, state)

    channels = CHANNELS_BY_CODE.get(code, ())
    return DispositionCandidate(
        code=code,
        name=disposition_name(code),
        family=family_for_code(code),
        supporting_event_ids=(),
        supporting_channels=(),
        rule_notes="Derived prior: no direct mapping rule fired.",
        reasoning=(
            "No direct semantic event mapped to this disposition.",
            f"Expected channels considered: {', '.join(channels) or 'none'}.",
            "Score comes from partial family/channel compatibility signals.",
        ),
        confidence=conf,
    )


def _generic_prior(code: str, state: DialogState) -> ConfidenceBreakdown:
    family = family_for_code(code)
    active = _family_active(state, family)
    if active:
        base = PRIOR_TUNING.active_family_base
        adjustments = [
            ConfidenceAdjustment(0.0, f"{family} family is active in dialog state.")
        ]
    else:
        base = PRIOR_TUNING.inactive_family_base
        adjustments = [
            ConfidenceAdjustment(0.0, f"{family} family is inactive in dialog state.")
        ]

    channels = CHANNELS_BY_CODE.get(code, ())
    adjustments.extend(_channel_adjustments(code, channels, state))
    adjustments.extend(_actor_adjustments(code, state))
    return _build_prior(base, adjustments)


def _si_ecs_prior(code: str, state: DialogState) -> ConfidenceBreakdown:
    family = family_for_code(code)
    base = (
        PRIOR_TUNING.active_family_base
        if _family_active(state, family)
        else PRIOR_TUNING.inactive_family_base
    )
    adjustments: List[ConfidenceAdjustment] = [
        ConfidenceAdjustment(0.0, f"{family} family prior for SI/ECS code.")
    ]
    si = state.si_ecs_state
    if code == "0018" and si.deduction_past:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.si_ecs_past_signal,
                "SI/ECS deduction-past signal present.",
            )
        )
    if code == "0029" and si.deduction_future:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.si_ecs_future_signal,
                "SI/ECS deduction-future signal present.",
            )
        )
    if code == "0029" and si.fund_available:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.si_ecs_fund_available,
                "Customer-side SI/ECS fund-available signal present.",
            )
        )
    if si.active_mentioned:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.si_ecs_active_mentioned,
                "SI/ECS active/mandate signal present.",
            )
        )
    if si.bouncing_mentioned:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.si_ecs_bouncing_mentioned,
                "SI/ECS bounce/non-payment signal present.",
            )
        )
    adjustments.extend(_channel_adjustments(code, CHANNELS_BY_CODE[code], state))
    return _build_prior(base, adjustments)


def _pickup_prior(state: DialogState) -> ConfidenceBreakdown:
    family = family_for_code("0021")
    base = (
        PRIOR_TUNING.active_family_base
        if _family_active(state, family)
        else PRIOR_TUNING.inactive_family_base
    )
    adjustments: List[ConfidenceAdjustment] = [
        ConfidenceAdjustment(0.0, "ASSURED family prior for pickup code.")
    ]
    pickup = state.pickup_state
    if pickup.offered:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.pickup_offered,
                "Pickup was offered in the dialog.",
            )
        )
    if pickup.address_exchanged:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.pickup_address_exchanged,
                "Address exchange supports pickup flow.",
            )
        )
    if pickup.offered and not pickup.accepted:
        adjustments.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.pickup_not_accepted,
                "Pickup was offered but no accept event fired.",
            )
        )
    adjustments.extend(_channel_adjustments("0021", CHANNELS_BY_CODE["0021"], state))
    return _build_prior(base, adjustments)


def _family_active(state: DialogState, family: str) -> bool:
    customer_events = state.customer_events()
    if family == "SUBMITTED":
        return any(e.event_type == EventType.PAYMENT_COMPLETED for e in customer_events)
    if family == "ASSURED":
        return any(
            e.event_type
            in (
                EventType.PAYMENT_COMMITMENT,
                EventType.SOFT_COMMITMENT,
                EventType.PICKUP_ACCEPT,
            )
            for e in customer_events
        )
    return False


def _channel_adjustments(
    code: str,
    channels: Iterable[str],
    state: DialogState,
) -> Tuple[ConfidenceAdjustment, ...]:
    out: List[ConfidenceAdjustment] = []
    family = family_for_code(code)
    for channel in channels:
        cs = state.channel_states.get(channel)
        if cs is None:
            continue
        out.append(
            ConfidenceAdjustment(
                PRIOR_TUNING.channel_mentioned,
                f"Expected channel {channel} appeared in dialog state.",
            )
        )
        opposite_aspect = (
            family == "SUBMITTED"
            and cs.customer_committed
            or family == "ASSURED"
            and cs.customer_completed
        )
        if opposite_aspect:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.opposite_aspect_channel_evidence,
                    f"Customer used expected channel {channel} in the opposite family.",
                )
            )
        if cs.customer_refused:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.customer_refused_channel,
                    f"Customer explicitly refused expected channel {channel}.",
                )
            )
    return tuple(out)


def _actor_adjustments(
    code: str,
    state: DialogState,
) -> Tuple[ConfidenceAdjustment, ...]:
    if code not in ("0011", "0016", "0022"):
        return ()
    actors = {
        e.actor for e in state.events if e.speaker_role == SpeakerRole.CUSTOMER
    } | {
        e.actor
        for e in state.events
        if e.event_type in (EventType.PAYMENT_COMPLETED, EventType.PAYMENT_COMMITMENT)
    }
    out: List[ConfidenceAdjustment] = []
    if code in ("0011", "0022"):
        if Actor.ADVISOR in actors:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.advisor_actor_match,
                    "Advisor actor evidence supports own-advisor disposition.",
                )
            )
        if Actor.GCLI_REP in actors:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.advisor_actor_mismatch,
                    "GCLI representative actor evidence weakens own-advisor disposition.",
                )
            )
    if code == "0016":
        if Actor.GCLI_REP in actors:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.gcli_rep_actor_match,
                    "GCLI representative actor evidence supports 0016.",
                )
            )
        if Actor.ADVISOR in actors:
            out.append(
                ConfidenceAdjustment(
                    PRIOR_TUNING.gcli_rep_actor_mismatch,
                    "Own-advisor actor evidence weakens 0016.",
                )
            )
    return tuple(out)


def _build_prior(
    base: float,
    adjustments: Iterable[ConfidenceAdjustment],
) -> ConfidenceBreakdown:
    adjustments = tuple(adjustments)
    raw = base + sum(a.delta for a in adjustments)
    score = round(max(PRIOR_TUNING.min_floor, min(PRIOR_TUNING.max_ceiling, raw)), 6)
    return ConfidenceBreakdown(
        base=base,
        adjustments=adjustments,
        score=score,
        min_floor=PRIOR_TUNING.min_floor,
        max_ceiling=PRIOR_TUNING.max_ceiling,
    )
