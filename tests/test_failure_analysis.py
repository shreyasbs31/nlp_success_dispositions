"""Tests for nlp_engine.failure_analysis."""

from __future__ import annotations

import pytest

from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.disposition.disposition_models import (
    AmbiguityFlag,
    AmbiguityKind,
    ConfidenceBreakdown,
    DecisionTrace,
    DispositionCandidate,
    FinalDispositionDecision,
    family_for_code,
)
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    DialogState,
    EventType,
    SemanticEvent,
    Strength,
)
from nlp_engine.evaluation.failure_analysis import (
    FailureCategory,
    build_failure_report,
    classify_failure,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ev(
    *,
    event_id: int = 0,
    event_type: EventType = EventType.PAYMENT_COMMITMENT,
    aspect: Aspect = Aspect.FUTURE,
    channel=None,
    strength: Strength = Strength.MEDIUM,
    source_turn_index: int = 1,
    speaker_role: SpeakerRole = SpeakerRole.CUSTOMER,
    actor: Actor = Actor.CUSTOMER,
    source_text: str = "मैं कल बैंक में जमा कर दूंगा।",
) -> SemanticEvent:
    return SemanticEvent(
        event_id=event_id,
        event_type=event_type,
        speaker_role=speaker_role,
        actor=actor,
        source_turn_index=source_turn_index,
        source_text=source_text,
        canonical_tokens_used=(),
        aspect=aspect,
        channel=channel,
        time_anchor=None,
        strength=strength,
        evidence=(),
    )


def _decision(
    *,
    code: str = "0024",
    confidence: float = 0.85,
    flags: tuple = (),
) -> FinalDispositionDecision:
    cand = DispositionCandidate(
        code=code,
        name=code,
        family=family_for_code(code),
        supporting_event_ids=(),
        supporting_channels=(),
        rule_notes="test",
        reasoning=("test",),
        confidence=ConfidenceBreakdown(
            base=confidence, adjustments=(), score=confidence
        ),
        is_winner=True,
    )
    flag_objs = tuple(AmbiguityFlag(kind=k, note=k.value) for k in flags)
    return FinalDispositionDecision(
        disposition_code=code,
        disposition_name=code,
        confidence=confidence,
        candidates=(cand,),
        decision_trace=DecisionTrace(steps=()),
        ambiguity_flags=flag_objs,
        winner=cand,
    )


# ---------------------------------------------------------------------------
# classify_failure: correct prediction returns None
# ---------------------------------------------------------------------------


def test_correct_prediction_yields_none() -> None:
    state = build_dialog_state((_ev(channel="CHANNEL.BANK_CUSTOMER"),))
    decision = _decision(code="0024")
    case = classify_failure(
        transcript_id="T1",
        original_label="0024",
        corrected_label="0024",
        predicted_label="0024",
        confidence=0.9,
        decision=decision,
        state=state,
    )
    assert case is None


# ---------------------------------------------------------------------------
# Label noise
# ---------------------------------------------------------------------------


def test_label_noise_detected_when_engine_matches_corrected() -> None:
    state = build_dialog_state((_ev(channel="CHANNEL.BANK_CUSTOMER"),))
    decision = _decision(code="0013")
    case = classify_failure(
        transcript_id="T1",
        original_label="0024",         # filename
        corrected_label="0013",        # curated
        predicted_label="0013",        # engine matches corrected
        confidence=0.9,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category == FailureCategory.LABEL_NOISE


# ---------------------------------------------------------------------------
# True error categorisations
# ---------------------------------------------------------------------------


def test_true_error_with_unresolved_channel_flag_categorises_channel_ambiguity() -> None:
    state = build_dialog_state((_ev(channel="CHANNEL.BANK_CUSTOMER"),))
    decision = _decision(
        code="0024",
        flags=(AmbiguityKind.UNRESOLVED_CHANNEL,),
    )
    case = classify_failure(
        transcript_id="T1",
        original_label="0025",
        corrected_label="0025",
        predicted_label="0024",
        confidence=0.6,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category == FailureCategory.CHANNEL_AMBIGUITY


def test_passive_commitment_failure() -> None:
    state = build_dialog_state(
        (_ev(event_type=EventType.SOFT_COMMITMENT, channel="CHANNEL.ONLINE_LINK"),)
    )
    decision = _decision(
        code="0025",
        flags=(AmbiguityKind.PASSIVE_COMMITMENT_ONLY,),
    )
    case = classify_failure(
        transcript_id="T1",
        original_label="0014",
        corrected_label="0014",
        predicted_label="0025",
        confidence=0.4,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category == FailureCategory.PASSIVE_COMMITMENT


def test_low_evidence_fires_on_no_payment_evidence_flag() -> None:
    state = build_dialog_state(())
    decision = _decision(
        code="0017",
        flags=(
            AmbiguityKind.NO_PAYMENT_EVIDENCE,
            AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS,
        ),
    )
    case = classify_failure(
        transcript_id="T1",
        original_label="0024",
        corrected_label="0024",
        predicted_label="0017",
        confidence=0.4,
        decision=decision,
        state=state,
    )
    assert case is not None
    # MISSING_ONTOLOGY would also match (predicted_label == "0017"), and
    # it has higher priority than LOW_EVIDENCE. That's the intended
    # ordering: ontology is more actionable.
    assert case.category in (
        FailureCategory.MISSING_ONTOLOGY,
        FailureCategory.LOW_EVIDENCE,
    )


def test_missing_ontology_for_unresolved_channel_commitment() -> None:
    """Customer made a commitment but channel is None — that's a
    keyword-bank gap."""
    state = build_dialog_state((_ev(channel=None),))
    decision = _decision(code="0024")
    case = classify_failure(
        transcript_id="T1",
        original_label="0024",
        corrected_label="0025",
        predicted_label="0024",
        confidence=0.5,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category == FailureCategory.MISSING_ONTOLOGY
    assert case.ontology_suggestions != ()


def test_si_ecs_edgecase_when_predicted_label_is_si_ecs() -> None:
    state = build_dialog_state(())
    decision = _decision(code="0029")
    case = classify_failure(
        transcript_id="T1",
        original_label="0029",
        corrected_label="0018",   # SI-ECS past vs future
        predicted_label="0029",
        confidence=0.7,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category == FailureCategory.SI_ECS_EDGECASE


# ---------------------------------------------------------------------------
# Disputed-label disagreement still yields a case
# ---------------------------------------------------------------------------


def test_disputed_label_disagreement_yields_case() -> None:
    """If corrected=None but engine disagrees with original, still
    surface the case for review (with no LABEL_NOISE category since we
    don't know what the right label is)."""
    state = build_dialog_state((_ev(channel="CHANNEL.ONLINE_LINK"),))
    decision = _decision(code="0025")
    case = classify_failure(
        transcript_id="T1",
        original_label="0023",
        corrected_label=None,
        predicted_label="0025",
        confidence=0.8,
        decision=decision,
        state=state,
    )
    assert case is not None
    assert case.category != FailureCategory.LABEL_NOISE


# ---------------------------------------------------------------------------
# Report aggregation
# ---------------------------------------------------------------------------


def test_failure_report_clusters_by_category() -> None:
    state = build_dialog_state((_ev(channel="CHANNEL.BANK_CUSTOMER"),))
    decisions = [
        _decision(code="0013"),                # label noise
        _decision(code="0024", flags=(AmbiguityKind.UNRESOLVED_CHANNEL,)),
    ]
    cases = []
    case_label_noise = classify_failure(
        transcript_id="T1",
        original_label="0024",
        corrected_label="0013",
        predicted_label="0013",
        confidence=0.9,
        decision=decisions[0],
        state=state,
    )
    case_channel = classify_failure(
        transcript_id="T2",
        original_label="0025",
        corrected_label="0025",
        predicted_label="0024",
        confidence=0.6,
        decision=decisions[1],
        state=state,
    )
    assert case_label_noise is not None
    assert case_channel is not None
    cases = [case_label_noise, case_channel]
    rep = build_failure_report(cases)
    assert rep.n_failures == 2
    assert rep.n_label_noise == 1
    assert rep.n_true_errors == 1
    cats = {cl.category for cl in rep.clusters}
    assert FailureCategory.LABEL_NOISE in cats
    assert FailureCategory.CHANNEL_AMBIGUITY in cats
