"""failure_analysis — taxonomy + clustering of incorrect predictions.

Goal: turn every misclassification into a labelled failure case with:

  * a category (the **taxonomy**),
  * the upstream evidence that caused it,
  * a one-line root-cause hint,
  * and (for ontology-fixable cases) a suggested keyword-bank
    expansion.

The taxonomy is intentionally reusable for future debugging — a new
incident in production can be tagged with the same labels.

What this module is NOT
-----------------------
It is not a magic root-cause oracle. It maps ambiguity flags and
dialog-state signals onto a categorical taxonomy. When more than one
category applies, the most actionable one wins (priority list below).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from ..disposition.disposition_models import (
    AmbiguityFlag,
    AmbiguityKind,
    FinalDispositionDecision,
)
from ..semantics.event_models import (
    ConflictKind,
    DialogState,
    EventType,
    Strength,
)
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Failure taxonomy
# ---------------------------------------------------------------------------


class FailureCategory(str, Enum):
    """Categorical taxonomy of why a prediction went wrong.

    Categories are ordered roughly by how *actionable* they are:
    LABEL_NOISE means the engine was right; ASR_NOISE means the audio
    is the problem; MISSING_ONTOLOGY is the most actionable engine-side
    fix.
    """

    LABEL_NOISE = "LABEL_NOISE"
    """Engine matches the curated `corrected_label` but disagrees with
    the original (filename) label. Not a true error."""

    MISSING_ONTOLOGY = "MISSING_ONTOLOGY"
    """A specific surface form was not in the keyword bank. Add it
    and the failure goes away."""

    CHANNEL_AMBIGUITY = "CHANNEL_AMBIGUITY"
    """The engine couldn't resolve a channel from the conversation
    (UNRESOLVED_CHANNEL flag, or CHANNEL_SWITCH conflict)."""

    TENSE_AMBIGUITY = "TENSE_AMBIGUITY"
    """Past vs future confusion — typically from PAST_AND_FUTURE_BOTH
    or TENSE_AMBIGUOUS flags."""

    PASSIVE_COMMITMENT = "PASSIVE_COMMITMENT"
    """The customer only affirmed an agent offer rather than
    actively committing. PASSIVE_COMMITMENT_ONLY flag."""

    LOW_EVIDENCE = "LOW_EVIDENCE"
    """No MEDIUM+ payment events. WEAK_EVIDENCE_ONLY flag, or
    fallback to 0017."""

    REFUSAL_AMBIGUITY = "REFUSAL_AMBIGUITY"
    """Customer refused then committed, or committed then refused."""

    MULTI_CHANNEL_COLLISION = "MULTI_CHANNEL_COLLISION"
    """The customer mentioned multiple distinct channels — a
    CHANNEL_SWITCH was detected but the engine still chose one."""

    SI_ECS_EDGECASE = "SI_ECS_EDGECASE"
    """SI-ECS-specific failure: past/future deduction confusion,
    mandate-active misreading, fund-availability disagreement."""

    SPEAKER_ATTRIBUTION = "SPEAKER_ATTRIBUTION"
    """The engine attributed a statement to the wrong speaker. The
    decision didn't surface a flag (because Phase 2 normalised
    confidently), but the prediction came from an agent statement."""

    ASR_NOISE = "ASR_NOISE"
    """Transcript is so corrupted that no engine improvement could
    plausibly recover the signal. Detected via very short turns,
    aggressive boilerplate strip, or missing semantic content."""

    UNCATEGORISED = "UNCATEGORISED"
    """Failure didn't match any taxonomy entry — needs manual review."""


# Priority order. When multiple categories apply, the FIRST one wins.
# Ordering reflects: actionability + uniqueness. LABEL_NOISE first
# because if the engine is actually correct, the category should
# reflect that — no further root-cause analysis needed.
_PRIORITY: Tuple[FailureCategory, ...] = (
    FailureCategory.LABEL_NOISE,
    FailureCategory.ASR_NOISE,
    FailureCategory.MISSING_ONTOLOGY,
    FailureCategory.SI_ECS_EDGECASE,
    FailureCategory.PASSIVE_COMMITMENT,
    FailureCategory.TENSE_AMBIGUITY,
    FailureCategory.REFUSAL_AMBIGUITY,
    FailureCategory.MULTI_CHANNEL_COLLISION,
    FailureCategory.CHANNEL_AMBIGUITY,
    FailureCategory.LOW_EVIDENCE,
    FailureCategory.SPEAKER_ATTRIBUTION,
    FailureCategory.UNCATEGORISED,
)


# ---------------------------------------------------------------------------
# Failure records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OntologyGapSuggestion:
    """Suggested keyword-bank entry that, if added, would have likely
    flipped this prediction."""

    canonical: str
    missing_surface_forms: Tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class FailureCase:
    """A single misclassification with category and evidence."""

    transcript_id: str
    true_label: Optional[str]                 # corrected_label
    original_label: str
    predicted_label: str
    confidence: float
    category: FailureCategory
    secondary_categories: Tuple[FailureCategory, ...]
    root_cause_hint: str
    ambiguity_flags: Tuple[AmbiguityKind, ...]
    ontology_suggestions: Tuple[OntologyGapSuggestion, ...]


@dataclass(frozen=True)
class FailureCluster:
    """All failures sharing a primary category."""

    category: FailureCategory
    cases: Tuple[FailureCase, ...]


@dataclass(frozen=True)
class FailureReport:
    """Full failure report."""

    cases: Tuple[FailureCase, ...]
    clusters: Tuple[FailureCluster, ...]
    n_failures: int
    n_label_noise: int
    n_true_errors: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_failure(
    *,
    transcript_id: str,
    original_label: str,
    corrected_label: Optional[str],
    predicted_label: str,
    confidence: float,
    decision: FinalDispositionDecision,
    state: DialogState,
) -> Optional[FailureCase]:
    """Classify a single prediction as a labelled failure case.

    Returns ``None`` if the prediction is *correct* against the
    corrected label — i.e. not a failure.

    A "failure" here is:
      * Engine disagrees with ``corrected_label`` (true error), OR
      * Engine disagrees with ``original_label`` while
        ``corrected_label`` is None (likely label noise, but flag
        for review).
    """
    is_label_noise = (
        corrected_label is not None
        and predicted_label == corrected_label
        and predicted_label != original_label
    )
    is_true_error = (
        corrected_label is not None
        and predicted_label != corrected_label
    )
    is_disputed_disagreement = (
        corrected_label is None
        and predicted_label != original_label
    )
    if not (is_label_noise or is_true_error or is_disputed_disagreement):
        return None

    flag_kinds = tuple(f.kind for f in decision.ambiguity_flags)
    matched: List[FailureCategory] = []

    if is_label_noise:
        matched.append(FailureCategory.LABEL_NOISE)

    if _looks_like_asr_noise(state):
        matched.append(FailureCategory.ASR_NOISE)

    if _looks_like_missing_ontology(state, decision):
        matched.append(FailureCategory.MISSING_ONTOLOGY)

    if _is_si_ecs_edgecase(state, predicted_label, corrected_label):
        matched.append(FailureCategory.SI_ECS_EDGECASE)

    if AmbiguityKind.PASSIVE_COMMITMENT_ONLY in flag_kinds:
        matched.append(FailureCategory.PASSIVE_COMMITMENT)

    if (
        AmbiguityKind.PAST_AND_FUTURE_BOTH in flag_kinds
        or AmbiguityKind.TENSE_AMBIGUOUS in flag_kinds
    ):
        matched.append(FailureCategory.TENSE_AMBIGUITY)

    if (
        AmbiguityKind.COMMITMENT_THEN_REFUSAL in flag_kinds
        or AmbiguityKind.REFUSAL_THEN_COMMITMENT in flag_kinds
    ):
        matched.append(FailureCategory.REFUSAL_AMBIGUITY)

    if AmbiguityKind.CHANNEL_SWITCH_DETECTED in flag_kinds:
        matched.append(FailureCategory.MULTI_CHANNEL_COLLISION)

    if AmbiguityKind.UNRESOLVED_CHANNEL in flag_kinds:
        matched.append(FailureCategory.CHANNEL_AMBIGUITY)

    if (
        AmbiguityKind.WEAK_EVIDENCE_ONLY in flag_kinds
        or AmbiguityKind.NO_PAYMENT_EVIDENCE in flag_kinds
        or AmbiguityKind.NO_CUSTOMER_COMMITMENT in flag_kinds
        or AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS in flag_kinds
    ):
        matched.append(FailureCategory.LOW_EVIDENCE)

    if _agent_only_evidence(state):
        matched.append(FailureCategory.SPEAKER_ATTRIBUTION)

    if not matched:
        matched.append(FailureCategory.UNCATEGORISED)

    # Pick the highest-priority matched category as the primary;
    # everything else becomes a secondary.
    primary = _pick_primary(matched)
    secondary = tuple(c for c in matched if c != primary)

    hint = _root_cause_hint(primary, predicted_label, corrected_label, state)
    suggestions = (
        _suggest_ontology_gaps(state, decision)
        if primary == FailureCategory.MISSING_ONTOLOGY
        else ()
    )

    return FailureCase(
        transcript_id=transcript_id,
        true_label=corrected_label,
        original_label=original_label,
        predicted_label=predicted_label,
        confidence=confidence,
        category=primary,
        secondary_categories=secondary,
        root_cause_hint=hint,
        ambiguity_flags=flag_kinds,
        ontology_suggestions=suggestions,
    )


def build_failure_report(
    cases: Sequence[FailureCase],
) -> FailureReport:
    """Cluster failure cases by primary category."""
    buckets: Dict[FailureCategory, List[FailureCase]] = {}
    for c in cases:
        buckets.setdefault(c.category, []).append(c)
    clusters = tuple(
        FailureCluster(category=cat, cases=tuple(cs))
        for cat, cs in sorted(
            buckets.items(), key=lambda kv: _PRIORITY.index(kv[0])
        )
    )
    return FailureReport(
        cases=tuple(cases),
        clusters=clusters,
        n_failures=len(cases),
        n_label_noise=sum(
            1 for c in cases if c.category == FailureCategory.LABEL_NOISE
        ),
        n_true_errors=sum(
            1 for c in cases if c.category != FailureCategory.LABEL_NOISE
        ),
    )


# ---------------------------------------------------------------------------
# Heuristics for each category
# ---------------------------------------------------------------------------


def _pick_primary(matched: List[FailureCategory]) -> FailureCategory:
    for cat in _PRIORITY:
        if cat in matched:
            return cat
    return FailureCategory.UNCATEGORISED


def _looks_like_asr_noise(state: DialogState) -> bool:
    """Crude detector for transcript-level ASR damage."""
    customer_turns = [
        e
        for e in state.events
        if e.speaker_role == SpeakerRole.CUSTOMER
    ]
    if not customer_turns:
        return False
    # If half or more of the customer events have a source_text of
    # under 5 characters, treat as ASR damage.
    short_text = sum(1 for e in customer_turns if len(e.source_text) < 5)
    return short_text >= max(2, len(customer_turns) // 2)


def _looks_like_missing_ontology(
    state: DialogState, decision: FinalDispositionDecision
) -> bool:
    """Heuristic: the engine fell back to 0017 OR has an unresolved
    channel despite the dialog state containing customer-side payment
    events with no canonical channel attached."""
    if decision.disposition_code == "0017":
        return True
    customer_commits = [
        e
        for e in state.events
        if e.speaker_role == SpeakerRole.CUSTOMER
        and e.event_type
        in (
            EventType.PAYMENT_COMMITMENT,
            EventType.PAYMENT_COMPLETED,
            EventType.SOFT_COMMITMENT,
        )
        and e.channel is None
    ]
    return len(customer_commits) >= 1


def _is_si_ecs_edgecase(
    state: DialogState,
    predicted_label: str,
    corrected_label: Optional[str],
) -> bool:
    """Detect SI-ECS-specific failures."""
    if predicted_label in ("0018", "0029"):
        return True
    if corrected_label in ("0018", "0029"):
        return True
    if state.si_ecs_state.active_mentioned:
        return True
    return False


def _agent_only_evidence(state: DialogState) -> bool:
    """True if the decision-relevant events all came from the agent."""
    relevant = [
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
    if not relevant:
        return False
    return all(e.speaker_role != SpeakerRole.CUSTOMER for e in relevant)


def _root_cause_hint(
    cat: FailureCategory,
    predicted: str,
    corrected: Optional[str],
    state: DialogState,
) -> str:
    if cat == FailureCategory.LABEL_NOISE:
        return (
            f"Engine matched curated label ({corrected}) but disagreed with "
            "filename — likely a mislabelled call-centre tag."
        )
    if cat == FailureCategory.MISSING_ONTOLOGY:
        return (
            "Customer payment intent was expressed in surface forms the "
            "keyword bank does not currently cover."
        )
    if cat == FailureCategory.CHANNEL_AMBIGUITY:
        return (
            "Channel could not be resolved from the transcript — multiple "
            "channels or no explicit channel mention."
        )
    if cat == FailureCategory.TENSE_AMBIGUITY:
        return (
            "Past vs future verb forms could not be cleanly distinguished."
        )
    if cat == FailureCategory.PASSIVE_COMMITMENT:
        return (
            "Customer only affirmed an agent-initiated offer rather than "
            "volunteering a commitment."
        )
    if cat == FailureCategory.LOW_EVIDENCE:
        return (
            "Engine had insufficient MEDIUM+ payment evidence to make a "
            "confident classification."
        )
    if cat == FailureCategory.REFUSAL_AMBIGUITY:
        return (
            "Customer expressed both refusal and commitment — the engine "
            "had to pick one."
        )
    if cat == FailureCategory.MULTI_CHANNEL_COLLISION:
        return (
            "Customer mentioned multiple distinct channels — a "
            "CHANNEL_SWITCH conflict was recorded."
        )
    if cat == FailureCategory.SI_ECS_EDGECASE:
        return (
            "SI-ECS-specific edge case: past vs future deduction or "
            "fund-availability disagreement."
        )
    if cat == FailureCategory.SPEAKER_ATTRIBUTION:
        return (
            "All decision-relevant events were attributed to the agent. "
            "Speaker-role inference may have flipped."
        )
    if cat == FailureCategory.ASR_NOISE:
        return (
            "Transcript appears heavily ASR-damaged (very short customer "
            "turns or missing semantic content)."
        )
    return "Uncategorised failure — manual review needed."


def _suggest_ontology_gaps(
    state: DialogState, decision: FinalDispositionDecision
) -> Tuple[OntologyGapSuggestion, ...]:
    """Generate concrete keyword-bank suggestions.

    Heuristic: for each customer-side payment-intent event with a
    None channel, harvest the source_text as a candidate variant. The
    suggested canonical is inferred from the decision's *expected*
    channel (or "CHANNEL.UNKNOWN" if no signal).
    """
    out: List[OntologyGapSuggestion] = []
    candidates = [
        e
        for e in state.events
        if e.speaker_role == SpeakerRole.CUSTOMER
        and e.event_type
        in (
            EventType.PAYMENT_COMMITMENT,
            EventType.PAYMENT_COMPLETED,
            EventType.SOFT_COMMITMENT,
        )
        and e.channel is None
    ]
    if not candidates:
        return ()

    surface_forms = tuple(
        e.source_text.strip() for e in candidates if e.source_text.strip()
    )
    if not surface_forms:
        return ()

    out.append(
        OntologyGapSuggestion(
            canonical="CHANNEL.<TBD — operator to pick>",
            missing_surface_forms=surface_forms[:5],
            rationale=(
                "Customer turn contained a payment-intent verb but no "
                "channel canonical was matched. Add the missing channel "
                "surface form(s) to keyword_bank.CHANNEL."
            ),
        )
    )
    return tuple(out)
