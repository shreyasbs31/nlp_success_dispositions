"""Tests for all-15 disposition full scoring."""

from __future__ import annotations

from nlp_engine.disposition.full_scoring import score_all_dispositions
from nlp_engine.disposition.disposition_models import (
    DISPOSITION_CODES,
    PRIOR_TUNING,
)
from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SIECSKind,
    SemanticEvent,
    Strength,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _ev(**kw) -> SemanticEvent:
    base = dict(
        event_id=kw.pop("event_id", 0),
        event_type=kw.pop("event_type", EventType.PAYMENT_COMMITMENT),
        speaker_role=kw.pop("speaker_role", SpeakerRole.CUSTOMER),
        actor=kw.pop("actor", Actor.CUSTOMER),
        source_turn_index=kw.pop("source_turn_index", 0),
        source_text="",
        canonical_tokens_used=(),
        aspect=kw.pop("aspect", Aspect.FUTURE),
        channel=kw.pop("channel", None),
        strength=kw.pop("strength", Strength.MEDIUM),
    )
    base.update(kw)
    return SemanticEvent(**base)


def _by_code(events):
    state = build_dialog_state(tuple(events))
    return {c.code: c for c in score_all_dispositions(state, ())}


def test_score_all_dispositions_returns_catalog_cardinality() -> None:
    scores = _by_code([])
    assert tuple(scores.keys()) == DISPOSITION_CODES
    assert len(scores) == 15


def test_active_family_scores_above_inactive_family() -> None:
    scores = _by_code(
        [
            _ev(
                event_type=EventType.PAYMENT_COMPLETED,
                aspect=Aspect.PAST,
                channel="CHANNEL.BANK_CUSTOMER",
            )
        ]
    )
    assert scores["0012"].confidence.score > scores["0023"].confidence.score


def test_channel_mention_boosts_matching_uncovered_code() -> None:
    scores = _by_code(
        [
            _ev(
                event_type=EventType.PAYMENT_COMMITMENT,
                aspect=Aspect.FUTURE,
                channel="CHANNEL.ONLINE_LINK",
            )
        ]
    )
    assert scores["0014"].confidence.score > scores["0012"].confidence.score
    reasons = [a.reason for a in scores["0014"].confidence.adjustments]
    assert any("CHANNEL.ONLINE_LINK" in reason for reason in reasons)


def test_channel_refusal_penalises_matching_uncovered_code() -> None:
    scores = _by_code(
        [
            _ev(
                event_id=0,
                event_type=EventType.PAYMENT_COMMITMENT,
                aspect=Aspect.FUTURE,
                channel="CHANNEL.BANK_CUSTOMER",
            ),
            _ev(
                event_id=1,
                event_type=EventType.CHANNEL_REFUSAL,
                channel="CHANNEL.BANK_CUSTOMER",
                aspect=Aspect.UNRESOLVED,
            ),
        ]
    )
    reasons = [a.reason for a in scores["0013"].confidence.adjustments]
    assert any("refused" in reason.lower() for reason in reasons)


def test_actor_disambiguation_splits_advisor_and_gcli_rep() -> None:
    advisor_scores = _by_code(
        [
            _ev(
                event_type=EventType.PAYMENT_COMPLETED,
                aspect=Aspect.PAST,
                channel="CHANNEL.ADVISOR_OWN",
                actor=Actor.ADVISOR,
            )
        ]
    )
    rep_scores = _by_code(
        [
            _ev(
                event_type=EventType.PAYMENT_COMPLETED,
                aspect=Aspect.PAST,
                channel="CHANNEL.GCLI_REP_OTHER",
                actor=Actor.GCLI_REP,
            )
        ]
    )
    assert advisor_scores["0011"].confidence.score > advisor_scores["0016"].confidence.score
    assert rep_scores["0016"].confidence.score > rep_scores["0011"].confidence.score


def test_si_ecs_prior_uses_state_flags() -> None:
    scores = _by_code(
        [
            _ev(
                event_type=EventType.SI_ECS_FRAME,
                channel="CHANNEL.SI_ECS",
                aspect=Aspect.FUTURE,
                si_ecs_kind=SIECSKind.FUND_AVAILABLE,
            )
        ]
    )
    assert scores["0029"].confidence.score > scores["0018"].confidence.score


def test_pickup_offered_without_accept_stays_low() -> None:
    scores = _by_code(
        [
            _ev(
                event_type=EventType.PICKUP_OFFER,
                speaker_role=SpeakerRole.AGENT,
                actor=Actor.GCLI_REP,
                channel="CHANNEL.PICKUP",
                aspect=Aspect.UNRESOLVED,
            )
        ]
    )
    assert scores["0021"].confidence.score <= PRIOR_TUNING.active_family_base


def test_uncovered_scores_are_clamped_to_prior_ceiling() -> None:
    scores = _by_code(
        [
            _ev(
                event_type=EventType.PAYMENT_COMPLETED,
                aspect=Aspect.PAST,
                channel="CHANNEL.SI_ECS",
            )
        ]
    )
    assert all(c.confidence.score <= PRIOR_TUNING.max_ceiling for c in scores.values())
