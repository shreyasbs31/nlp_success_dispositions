"""decision_engine — orchestrator from DialogState to FinalDispositionDecision.

The engine:

  1. Calls ``generate_candidates`` on the dialog state.
  2. Applies the dominance policies:
       a) PAST dominates FUTURE (Submitted beats Assured if both exist).
       b) Pickup is special: PICKUP_ACCEPT candidate dominates any
          BRANCH commitment whose only purpose was as a precursor.
  3. Ranks the remaining candidates by confidence.
  4. Builds a decision trace and ambiguity flags.
  5. Returns the immutable ``FinalDispositionDecision``.

Everything the engine does is recorded in the ``DecisionTrace`` so a
domain expert can read why a particular disposition was chosen.

Recency note
------------
Earlier turns of this code used recency as a decision factor (a
"gated-latest channel switch" bonus). That has been removed: a
customer's later but weaker statement should never override an
earlier stronger commitment. Channel switches are still detected and
surfaced as a CHANNEL_SWITCH conflict + confidence penalty, but they
no longer flip which candidate wins. ``DialogState.latest_commitment``
remains queryable for debugging but is unused here.
"""

from __future__ import annotations

from typing import List, Tuple

from ..semantics.dialog_state import build_dialog_state
from .disposition_mapper import generate_candidates
from .full_scoring import score_all_dispositions
from .disposition_models import (
    AmbiguityFlag,
    AmbiguityKind,
    DecisionStep,
    DecisionTrace,
    ConfidenceAdjustment,
    ConfidenceBreakdown,
    DispositionCandidate,
    FinalDispositionDecision,
    DISPOSITION_CODES,
    SUBMITTED_FAMILY,
    ASSURED_FAMILY,
)
from ..semantics.event_extractor import extract_events
from ..semantics.event_models import (
    ConflictKind,
    DialogState,
    EventType,
    SemanticEvent,
    Strength,
)
from ..preprocessing.normalize import NormalizedTranscript, normalize_file
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def classify_dialog_state(
    state: DialogState,
    *,
    top_k: int = 3,
    min_score_threshold: float = 0.0,
) -> FinalDispositionDecision:
    """Run the decision engine on an already-built dialog state.

    This is the canonical Phase 4 entry point. The mapping table,
    confidence engine, and dominance policy all live here."""
    raw_candidates = list(generate_candidates(state))
    trace_steps: List[DecisionStep] = []
    trace_steps.append(
        DecisionStep(
            kind="candidates_generated",
            detail=(
                f"{len(raw_candidates)} candidate disposition(s) emitted "
                f"by the mapper."
            ),
        )
    )

    if not raw_candidates:
        # Shouldn't happen — generate_candidates always emits at least
        # the fallback. Guard defensively.
        raise RuntimeError("disposition mapper returned no candidates")

    ranked = _rank_all_fifteen(raw_candidates, state, trace_steps)
    winner = ranked[0]
    trace_steps.append(
        DecisionStep(
            kind="winner_selected",
            detail=(
                f"Winner: {winner.code} ({winner.name}) "
                f"@ confidence {winner.confidence.score:.2f}."
            ),
            event_ids=winner.supporting_event_ids,
        )
    )

    ambiguity_flags = _build_ambiguity_flags(state, winner, ranked)
    if ambiguity_flags:
        trace_steps.append(
            DecisionStep(
                kind="ambiguity_flagged",
                detail=", ".join(f.kind.value for f in ambiguity_flags),
            )
        )

    # Mark the winner; produce immutable copies with rejection reasons.
    finalized = _finalize_candidates(ranked)
    filtered = tuple(
        c for c in finalized if c.confidence.score >= min_score_threshold
    )
    top_candidates = filtered[:top_k]
    trace_steps.append(
        DecisionStep(
            kind="top_k_selected",
            detail=(
                f"Top {len(top_candidates)} candidate(s) selected "
                f"from {len(filtered)} above threshold {min_score_threshold:.2f}: "
                + " | ".join(
                    f"{c.rank}:{c.code}@{c.confidence.score:.2f}"
                    for c in top_candidates
                )
            ),
        )
    )

    return FinalDispositionDecision(
        disposition_code=winner.code,
        disposition_name=winner.name,
        confidence=winner.confidence.score,
        candidates=finalized,
        decision_trace=DecisionTrace(steps=tuple(trace_steps)),
        ambiguity_flags=ambiguity_flags,
        winner=finalized[0],
        top_candidates=top_candidates,
        all_scores=finalized,
        top_k=top_k,
        min_score_threshold=min_score_threshold,
    )


def classify_normalized(
    transcript: NormalizedTranscript,
    *,
    top_k: int = 3,
    min_score_threshold: float = 0.0,
) -> FinalDispositionDecision:
    """End-to-end from a NormalizedTranscript (skips the Phase 2 parser)."""
    events = extract_events(transcript)
    state = build_dialog_state(events)
    return classify_dialog_state(
        state, top_k=top_k, min_score_threshold=min_score_threshold
    )


def classify_file(
    path: str,
    *,
    top_k: int = 3,
    min_score_threshold: float = 0.0,
) -> FinalDispositionDecision:
    """End-to-end from a raw Deepgram transcript file."""
    nt = normalize_file(path)
    return classify_normalized(
        nt, top_k=top_k, min_score_threshold=min_score_threshold
    )


# ---------------------------------------------------------------------------
# Dominance + ranking policy
# ---------------------------------------------------------------------------


def _rank_all_fifteen(
    candidates: List[DispositionCandidate],
    state: DialogState,
    trace_steps: List[DecisionStep],
) -> List[DispositionCandidate]:
    """Build all 15 disposition scores and return them in rank order."""
    submitted = [c for c in candidates if c.code in SUBMITTED_FAMILY]
    assured = [c for c in candidates if c.code in ASSURED_FAMILY]
    if submitted and assured:
        trace_steps.append(
            DecisionStep(
                kind="dominance_applied",
                detail=(
                    "Submitted (past) candidate present — past evidence "
                    "is retained as the stronger triggered family while "
                    "all 15 scores remain visible."
                ),
            )
        )
    if any(c.code == "0021" for c in candidates) and any(
        c.code == "0023" for c in candidates
    ):
        trace_steps.append(
            DecisionStep(
                kind="dominance_applied",
                detail=(
                    "PICKUP_ACCEPT confirmed; Branch (0023) precursor "
                    "remains scored but pickup is treated as the stronger "
                    "triggered candidate."
                ),
            )
        )

    full = list(score_all_dispositions(state, tuple(candidates)))
    full = _apply_pickup_precedence_score(full)
    full.sort(key=_rank_key, reverse=True)
    trace_steps.append(
        DecisionStep(
            kind="all_15_scored",
            detail=" | ".join(
                f"{c.code}@{c.confidence.score:.2f}" for c in full
            ),
        )
    )
    trace_steps.append(
        DecisionStep(
            kind="candidates_ranked",
            detail=" | ".join(
                f"{i + 1}:{c.code}@{c.confidence.score:.2f}"
                for i, c in enumerate(full)
            ),
        )
    )
    return full


def _rank_key(c: DispositionCandidate) -> Tuple[float, int, int]:
    triggered_priority = 1 if c.supporting_event_ids else 0
    family_priority = 1 if c.code in SUBMITTED_FAMILY else 0
    catalog_priority = len(DISPOSITION_CODES) - DISPOSITION_CODES.index(c.code)
    return (
        round(c.confidence.score, 6),
        triggered_priority,
        family_priority,
        catalog_priority,
    )


def _apply_pickup_precedence_score(
    candidates: List[DispositionCandidate],
) -> List[DispositionCandidate]:
    pickup = next(
        (c for c in candidates if c.code == "0021" and c.supporting_event_ids),
        None,
    )
    branch = next(
        (c for c in candidates if c.code == "0023" and c.supporting_event_ids),
        None,
    )
    if pickup is None or branch is None:
        return candidates

    target = round(
        min(0.99, max(pickup.confidence.score, branch.confidence.score + 0.01)),
        6,
    )
    if target <= pickup.confidence.score:
        return candidates

    delta = target - pickup.confidence.score
    adjusted_conf = ConfidenceBreakdown(
        base=pickup.confidence.base,
        adjustments=pickup.confidence.adjustments
        + (
            ConfidenceAdjustment(
                delta,
                "Pickup acceptance dominates branch precursor.",
            ),
        ),
        score=target,
        min_floor=pickup.confidence.min_floor,
        max_ceiling=pickup.confidence.max_ceiling,
    )
    adjusted_pickup = DispositionCandidate(
        code=pickup.code,
        name=pickup.name,
        family=pickup.family,
        supporting_event_ids=pickup.supporting_event_ids,
        supporting_channels=pickup.supporting_channels,
        rule_notes=pickup.rule_notes,
        reasoning=pickup.reasoning
        + ("Pickup acceptance treated as stronger than branch precursor.",),
        confidence=adjusted_conf,
        rejection_reason=pickup.rejection_reason,
        is_winner=pickup.is_winner,
        rank=pickup.rank,
    )
    return [adjusted_pickup if c.code == "0021" else c for c in candidates]


def _strength_rank(strength: Strength) -> int:
    order = {
        Strength.VERY_WEAK: 0,
        Strength.WEAK: 1,
        Strength.MEDIUM: 2,
        Strength.STRONG: 3,
    }
    return order[strength]


# ---------------------------------------------------------------------------
# Ambiguity flag construction
# ---------------------------------------------------------------------------


def _build_ambiguity_flags(
    state: DialogState,
    winner: DispositionCandidate,
    ranked: List[DispositionCandidate],
) -> Tuple[AmbiguityFlag, ...]:
    flags: List[AmbiguityFlag] = []

    # No payment evidence
    if winner.code == "0017" and not winner.supporting_event_ids:
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.NO_PAYMENT_EVIDENCE,
                note="Fallback chosen because no payment events were extracted.",
            )
        )
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS,
                note="0017 emitted as the catch-all SUCCESS disposition.",
            )
        )

    # Unresolved channel on winner
    if not winner.supporting_channels and winner.code != "0021":
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.UNRESOLVED_CHANNEL,
                note="Winner has no supporting channel canonical.",
            )
        )

    # Passive-commitment-only call
    customer_commits = [
        e
        for e in state.events
        if e.speaker_role == SpeakerRole.CUSTOMER
        and e.event_type
        in (
            EventType.PAYMENT_COMMITMENT,
            EventType.SOFT_COMMITMENT,
            EventType.PICKUP_ACCEPT,
        )
    ]
    if customer_commits and all(
        e.event_type == EventType.SOFT_COMMITMENT for e in customer_commits
    ):
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.PASSIVE_COMMITMENT_ONLY,
                note="Every customer commitment in this call is passive.",
            )
        )

    # Weak evidence only — no MEDIUM+ events anywhere
    relevant_events = [
        e
        for e in state.events
        if e.event_type
        in (
            EventType.PAYMENT_COMMITMENT,
            EventType.PAYMENT_COMPLETED,
            EventType.SOFT_COMMITMENT,
            EventType.PICKUP_ACCEPT,
        )
    ]
    if relevant_events and all(
        _strength_rank(e.strength) < _strength_rank(Strength.MEDIUM)
        for e in relevant_events
    ):
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.WEAK_EVIDENCE_ONLY,
                note="No MEDIUM+ payment events were extracted.",
            )
        )

    # No customer commitment at all
    if not customer_commits and not any(
        e
        for e in state.events
        if e.speaker_role == SpeakerRole.CUSTOMER
        and e.event_type == EventType.PAYMENT_COMPLETED
    ):
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.NO_CUSTOMER_COMMITMENT,
                note="No customer-side commitment or completion found.",
            )
        )

    # Conflict-derived flags
    for c in state.conflicts:
        if c.kind == ConflictKind.CHANNEL_SWITCH:
            flags.append(
                AmbiguityFlag(
                    kind=AmbiguityKind.CHANNEL_SWITCH_DETECTED, note=c.note
                )
            )
        elif c.kind == ConflictKind.REFUSAL_THEN_COMMITMENT:
            flags.append(
                AmbiguityFlag(
                    kind=AmbiguityKind.REFUSAL_THEN_COMMITMENT, note=c.note
                )
            )
        elif c.kind == ConflictKind.COMMITMENT_THEN_REFUSAL:
            flags.append(
                AmbiguityFlag(
                    kind=AmbiguityKind.COMMITMENT_THEN_REFUSAL, note=c.note
                )
            )
        elif c.kind == ConflictKind.PAST_AND_FUTURE_BOTH:
            flags.append(
                AmbiguityFlag(
                    kind=AmbiguityKind.PAST_AND_FUTURE_BOTH, note=c.note
                )
            )
        elif c.kind == ConflictKind.TENSE_AMBIGUOUS:
            flags.append(
                AmbiguityFlag(
                    kind=AmbiguityKind.TENSE_AMBIGUOUS, note=c.note
                )
            )

    # SI-ECS inferred (winner is 0018/0029 and supporting_event_ids
    # come from state.si_ecs_state, not a single payment event).
    if winner.code in ("0018", "0029") and "State-derived" in winner.rule_notes:
        flags.append(
            AmbiguityFlag(
                kind=AmbiguityKind.SI_ECS_INFERRED,
                note="SI/ECS disposition inferred from dialog state, not a direct event.",
            )
        )

    return tuple(flags)


# ---------------------------------------------------------------------------
# Final candidate finalisation
# ---------------------------------------------------------------------------


def _finalize_candidates(
    ranked: List[DispositionCandidate],
) -> Tuple[DispositionCandidate, ...]:
    """Mark the winner and write rejection reasons on non-winners."""
    if not ranked:
        return ()
    out: List[DispositionCandidate] = []
    for i, c in enumerate(ranked):
        if i == 0:
            out.append(
                _replace_candidate(
                    c, is_winner=True, rejection_reason="", rank=i + 1
                )
            )
        else:
            rr = (
                f"Lower confidence than winner "
                f"({ranked[0].code}@{ranked[0].confidence.score:.2f})."
            )
            out.append(
                _replace_candidate(
                    c, is_winner=False, rejection_reason=rr, rank=i + 1
                )
            )
    return tuple(out)


def _replace_candidate(
    c: DispositionCandidate,
    *,
    is_winner: bool,
    rejection_reason: str,
    rank: int,
) -> DispositionCandidate:
    return DispositionCandidate(
        code=c.code,
        name=c.name,
        family=c.family,
        supporting_event_ids=c.supporting_event_ids,
        supporting_channels=c.supporting_channels,
        rule_notes=c.rule_notes,
        reasoning=c.reasoning,
        confidence=c.confidence,
        is_winner=is_winner,
        rejection_reason=rejection_reason,
        rank=rank,
    )
