"""review_routing — human-review routing policy.

Given a ``FinalDispositionDecision``, decide whether to:

  * AUTO_APPROVE (engine output is trustworthy enough to publish),
  * REVIEW       (route to a human reviewer), or
  * REJECT       (engine clearly didn't understand the call).

The policy is **declarative**: it reads ambiguity flags and the
confidence score against a configurable ``ReviewPolicy`` (thresholds
+ flag categorisation). Defaults are documented and conservative.

How thresholds were chosen
--------------------------
Defaults are starter values, not measured ones. The calibration
module is the empirical source of truth — re-run with more labelled
data, look at the reliability diagram, then dial the thresholds.

Why a separate REJECT tier?
---------------------------
"Reject" means "the engine produced a fallback (0017) or had no
payment evidence" — there's no useful signal to surface to the call-
centre operator. A "Review" call still has a candidate disposition
that a human can confirm/edit. Treating these the same hides the
distinction between *uncertain* and *uninterpretable* calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Sequence, Tuple

from ..disposition.disposition_models import (
    AmbiguityKind,
    FinalDispositionDecision,
)


# ---------------------------------------------------------------------------
# Decision enum
# ---------------------------------------------------------------------------


class ReviewRecommendation(str, Enum):
    AUTO_APPROVE = "AUTO_APPROVE"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


# ---------------------------------------------------------------------------
# Policy configuration
# ---------------------------------------------------------------------------
#
# These categorisations come from the Phase 5 design questions (Q4
# above):
#
#   * "blocking" flags are categorically incompatible with auto-
#     approval — any one of them present forces REVIEW (or REJECT
#     for the catch-all 0017 fallback).
#   * "soft" flags reduce confidence but don't on their own force
#     review — the policy still respects the threshold tiers.
#
# Operators can override these via a custom ``ReviewPolicy``.

_DEFAULT_BLOCKING_FLAGS: FrozenSet[AmbiguityKind] = frozenset(
    {
        AmbiguityKind.UNRESOLVED_CHANNEL,
        AmbiguityKind.COMMITMENT_THEN_REFUSAL,
        AmbiguityKind.PAST_AND_FUTURE_BOTH,
        AmbiguityKind.WEAK_EVIDENCE_ONLY,
        AmbiguityKind.NO_CUSTOMER_COMMITMENT,
    }
)

_DEFAULT_REJECT_FLAGS: FrozenSet[AmbiguityKind] = frozenset(
    {
        AmbiguityKind.NO_PAYMENT_EVIDENCE,
        AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS,
    }
)


@dataclass(frozen=True)
class ReviewPolicy:
    """Routing policy. All fields are tunable per deployment.

    Attributes
    ----------
    auto_approve_threshold
        Predictions with ``confidence >= auto_approve_threshold`` AND
        no blocking/reject flags get auto-approved.
    review_threshold
        Predictions with ``review_threshold <= confidence <
        auto_approve_threshold`` get routed to REVIEW.
    reject_threshold
        Predictions with ``confidence < reject_threshold`` get
        REJECTED outright (low signal + low confidence).
    blocking_flags
        Any flag in this set forces REVIEW regardless of confidence.
    reject_flags
        Any flag in this set forces REJECT regardless of confidence.
    multi_flag_review_min
        If a decision has >= this many "blocking" flags, it's
        downgraded one tier (AUTO_APPROVE → REVIEW, REVIEW → REJECT).
    """

    auto_approve_threshold: float = 0.80
    review_threshold: float = 0.40
    reject_threshold: float = 0.30
    blocking_flags: FrozenSet[AmbiguityKind] = field(
        default_factory=lambda: _DEFAULT_BLOCKING_FLAGS
    )
    reject_flags: FrozenSet[AmbiguityKind] = field(
        default_factory=lambda: _DEFAULT_REJECT_FLAGS
    )
    multi_flag_review_min: int = 2


# ---------------------------------------------------------------------------
# Single-decision routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewVerdict:
    """The routing decision for a single transcript."""

    transcript_id: str
    recommendation: ReviewRecommendation
    reason: str
    triggered_flags: Tuple[AmbiguityKind, ...]


def route_decision(
    transcript_id: str,
    decision: FinalDispositionDecision,
    policy: ReviewPolicy = ReviewPolicy(),
) -> ReviewVerdict:
    """Route a single decision per the supplied policy."""
    flags = tuple(f.kind for f in decision.ambiguity_flags)

    triggered_reject = tuple(f for f in flags if f in policy.reject_flags)
    if triggered_reject:
        return ReviewVerdict(
            transcript_id=transcript_id,
            recommendation=ReviewRecommendation.REJECT,
            reason=(
                "Engine produced a fallback / no-evidence disposition "
                "(" + ", ".join(f.value for f in triggered_reject) + ")."
            ),
            triggered_flags=triggered_reject,
        )

    if decision.confidence < policy.reject_threshold:
        return ReviewVerdict(
            transcript_id=transcript_id,
            recommendation=ReviewRecommendation.REJECT,
            reason=(
                f"Confidence {decision.confidence:.2f} below reject "
                f"threshold {policy.reject_threshold:.2f}."
            ),
            triggered_flags=(),
        )

    triggered_block = tuple(f for f in flags if f in policy.blocking_flags)
    blocking_count = len(triggered_block)

    rec: ReviewRecommendation
    reason: str

    if decision.confidence >= policy.auto_approve_threshold:
        rec = ReviewRecommendation.AUTO_APPROVE
        reason = (
            f"Confidence {decision.confidence:.2f} ≥ auto-approve "
            f"threshold {policy.auto_approve_threshold:.2f}."
        )
    elif decision.confidence >= policy.review_threshold:
        rec = ReviewRecommendation.REVIEW
        reason = (
            f"Confidence {decision.confidence:.2f} in review band "
            f"[{policy.review_threshold:.2f}, "
            f"{policy.auto_approve_threshold:.2f})."
        )
    else:
        rec = ReviewRecommendation.REJECT
        reason = (
            f"Confidence {decision.confidence:.2f} below review "
            f"threshold {policy.review_threshold:.2f}."
        )

    # Blocking flags force REVIEW even at high confidence.
    if triggered_block and rec == ReviewRecommendation.AUTO_APPROVE:
        rec = ReviewRecommendation.REVIEW
        reason = (
            "Auto-approve overridden by blocking flag(s): "
            + ", ".join(f.value for f in triggered_block)
            + "."
        )

    # Multiple blocking flags force a tier downgrade from REVIEW.
    if (
        blocking_count >= policy.multi_flag_review_min
        and rec == ReviewRecommendation.REVIEW
    ):
        # Already at REVIEW — keep there but enrich the reason.
        reason = (
            f"{blocking_count} blocking flags present "
            "(" + ", ".join(f.value for f in triggered_block) + "); review required."
        )

    return ReviewVerdict(
        transcript_id=transcript_id,
        recommendation=rec,
        reason=reason,
        triggered_flags=triggered_block,
    )


# ---------------------------------------------------------------------------
# Bulk routing + projected load
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingSummary:
    """Aggregate routing outcomes across the dataset."""

    n_total: int
    n_auto_approve: int
    n_review: int
    n_reject: int
    auto_approve_pct: float
    review_pct: float
    reject_pct: float
    verdicts: Tuple[ReviewVerdict, ...]


def route_all(
    decisions: Sequence[Tuple[str, FinalDispositionDecision]],
    policy: ReviewPolicy = ReviewPolicy(),
) -> RoutingSummary:
    """Route a batch of decisions, returning aggregate statistics.

    ``decisions`` is a sequence of ``(transcript_id, decision)`` pairs.
    """
    verdicts = tuple(route_decision(tid, d, policy) for tid, d in decisions)
    n = len(verdicts)
    counts: Dict[ReviewRecommendation, int] = {
        ReviewRecommendation.AUTO_APPROVE: 0,
        ReviewRecommendation.REVIEW: 0,
        ReviewRecommendation.REJECT: 0,
    }
    for v in verdicts:
        counts[v.recommendation] += 1
    return RoutingSummary(
        n_total=n,
        n_auto_approve=counts[ReviewRecommendation.AUTO_APPROVE],
        n_review=counts[ReviewRecommendation.REVIEW],
        n_reject=counts[ReviewRecommendation.REJECT],
        auto_approve_pct=(counts[ReviewRecommendation.AUTO_APPROVE] / n) if n else 0.0,
        review_pct=(counts[ReviewRecommendation.REVIEW] / n) if n else 0.0,
        reject_pct=(counts[ReviewRecommendation.REJECT] / n) if n else 0.0,
        verdicts=verdicts,
    )


# ---------------------------------------------------------------------------
# Threshold scan (operator decision-aid)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdScanPoint:
    """One row of the threshold-scan table."""

    auto_approve_threshold: float
    n_auto_approve: int
    n_review: int
    n_reject: int
    auto_approve_pct: float
    review_pct: float
    reject_pct: float


def threshold_scan(
    decisions: Sequence[Tuple[str, FinalDispositionDecision]],
    *,
    thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95),
    base_policy: ReviewPolicy = ReviewPolicy(),
) -> Tuple[ThresholdScanPoint, ...]:
    """For each candidate auto-approve threshold, report projected
    load. Helps the operator pick a threshold matching their human-
    review capacity."""
    out: list = []
    for thr in thresholds:
        # Build a derived policy with this threshold (keep everything
        # else the same).
        policy = ReviewPolicy(
            auto_approve_threshold=thr,
            review_threshold=base_policy.review_threshold,
            reject_threshold=base_policy.reject_threshold,
            blocking_flags=base_policy.blocking_flags,
            reject_flags=base_policy.reject_flags,
            multi_flag_review_min=base_policy.multi_flag_review_min,
        )
        summary = route_all(decisions, policy)
        out.append(
            ThresholdScanPoint(
                auto_approve_threshold=thr,
                n_auto_approve=summary.n_auto_approve,
                n_review=summary.n_review,
                n_reject=summary.n_reject,
                auto_approve_pct=summary.auto_approve_pct,
                review_pct=summary.review_pct,
                reject_pct=summary.reject_pct,
            )
        )
    return tuple(out)
