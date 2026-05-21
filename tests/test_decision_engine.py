"""Tests for decision_engine — dominance policies + end-to-end."""

from __future__ import annotations

import time
from typing import List

from nlp_engine.disposition.decision_engine import (
    classify_dialog_state,
    classify_file,
)
from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.disposition.disposition_models import (
    AmbiguityKind,
    DISPOSITION_CODES,
    PRIOR_TUNING,
)
from nlp_engine.semantics.event_extractor import extract_events
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SemanticEvent,
    Strength,
    TimeAnchor,
)
from nlp_engine.preprocessing.normalize import normalize_file, normalize_text
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _ev(**kw) -> SemanticEvent:
    base = dict(
        event_id=kw.pop("event_id", 0),
        event_type=kw.pop("event_type", EventType.PAYMENT_COMMITMENT),
        speaker_role=kw.pop("speaker_role", SpeakerRole.CUSTOMER),
        actor=kw.pop("actor", Actor.CUSTOMER),
        source_turn_index=kw.pop("source_turn_index", 0),
        source_text=kw.pop("source_text", ""),
        canonical_tokens_used=kw.pop("canonical_tokens_used", ()),
        aspect=kw.pop("aspect", Aspect.FUTURE),
        channel=kw.pop("channel", None),
        strength=kw.pop("strength", Strength.MEDIUM),
    )
    base.update(kw)
    return SemanticEvent(**base)


def _make_transcript(turns):
    header = """\
======================================================================
Account: Test
Call: Test
File: x.wav
Transcript ID: 0000
Language: hi
Duration: 0m 30s
Confidence: 0.9
======================================================================

--- Speaker Transcript ---

"""
    lines = []
    for i, (sp, text) in enumerate(turns):
        s = i * 5.0
        e = s + 5.0
        lines.append(
            f"[{int(s // 60):02d}:{s % 60:06.3f} --> "
            f"{int(e // 60):02d}:{e % 60:06.3f}] {sp} conf=0.9:"
        )
        lines.append(f"  {text}")
        lines.append("")
    return header + "\n".join(lines)


# ---------------------------------------------------------------------------
# Dominance: PAST beats FUTURE
# ---------------------------------------------------------------------------


def test_past_completion_dominates_concurrent_future_commitment() -> None:
    past = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    future = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.MEDIUM,
        source_turn_index=8,
    )
    decision = classify_dialog_state(build_dialog_state((past, future)))
    assert decision.disposition_code == "0013"
    assert any(
        s.kind == "dominance_applied" for s in decision.decision_trace.steps
    )


# ---------------------------------------------------------------------------
# Pickup dominates BRANCH precursor
# ---------------------------------------------------------------------------


def test_pickup_accept_drops_branch_precursor() -> None:
    branch = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BRANCH_GC",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    offer = _ev(
        event_id=1,
        event_type=EventType.PICKUP_OFFER,
        speaker_role=SpeakerRole.AGENT,
        actor=Actor.GCLI_REP,
        channel="CHANNEL.PICKUP",
        source_turn_index=6,
        aspect=Aspect.UNRESOLVED,
    )
    accept = _ev(
        event_id=2,
        event_type=EventType.PICKUP_ACCEPT,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        channel="CHANNEL.PICKUP",
        source_turn_index=8,
        strength=Strength.STRONG,
        bound_event_ids=(1,),
    )
    decision = classify_dialog_state(
        build_dialog_state((branch, offer, accept))
    )
    assert decision.disposition_code == "0021"
    # Winner is 0021; 0023 remains visible as a scored precursor.
    codes = [c.code for c in decision.candidates]
    assert "0023" in codes


# ---------------------------------------------------------------------------
# Channel switches: strongest wins (recency is not a factor)
# ---------------------------------------------------------------------------


def test_strongest_commitment_wins_even_when_later_commitment_weaker() -> None:
    """A later, weaker channel switch must NOT override an earlier
    stronger commitment. The CHANNEL_SWITCH conflict is still recorded
    on the dialog state and penalises confidence, but the winner is
    determined by strength alone."""
    early_bank = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    later_online = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.MEDIUM,
        source_turn_index=15,
    )
    decision = classify_dialog_state(
        build_dialog_state((early_bank, later_online))
    )
    assert decision.disposition_code == "0024"   # strongest (Bank) wins
    # The channel switch must still surface as an ambiguity flag.
    assert any(
        f.kind == AmbiguityKind.CHANNEL_SWITCH_DETECTED
        for f in decision.ambiguity_flags
    )


def test_strongest_commitment_wins_when_later_commitment_very_weak() -> None:
    early_bank = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    later_weak_online = _ev(
        event_id=1,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.VERY_WEAK,
        source_turn_index=15,
    )
    decision = classify_dialog_state(
        build_dialog_state((early_bank, later_weak_online))
    )
    assert decision.disposition_code == "0024"   # bank wins


# ---------------------------------------------------------------------------
# Conflict-derived confidence penalties
# ---------------------------------------------------------------------------


def test_commitment_then_refusal_penalises_confidence() -> None:
    commit = _ev(
        event_id=0,
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=3,
    )
    refusal = _ev(
        event_id=1,
        event_type=EventType.CHANNEL_REFUSAL,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
        source_turn_index=7,
    )
    state = build_dialog_state((commit, refusal))
    decision = classify_dialog_state(state)
    # Commitment is the only candidate; confidence should be reduced
    # by the commitment-then-refusal penalty.
    winner_adjusts = [a.reason for a in decision.winner.confidence.adjustments]
    assert any(
        "committed then refused" in r.lower() for r in winner_adjusts
    )
    assert decision.has_ambiguity
    assert any(
        f.kind == AmbiguityKind.COMMITMENT_THEN_REFUSAL
        for f in decision.ambiguity_flags
    )


# ---------------------------------------------------------------------------
# Ambiguity flags
# ---------------------------------------------------------------------------


def test_passive_commitment_only_flag_fires() -> None:
    soft = _ev(
        event_type=EventType.SOFT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.VERY_WEAK,
        notes="Passive commitment: customer affirmed an agent offer on CHANNEL.ONLINE_LINK without using a future verb.",
    )
    state = build_dialog_state((soft,))
    decision = classify_dialog_state(state)
    assert decision.disposition_code == "0025"
    assert any(
        f.kind == AmbiguityKind.PASSIVE_COMMITMENT_ONLY
        for f in decision.ambiguity_flags
    )


def test_no_payment_evidence_emits_fallback_with_flags() -> None:
    state = build_dialog_state(())
    decision = classify_dialog_state(state)
    assert decision.disposition_code == "0017"
    assert decision.is_low_confidence
    flag_kinds = {f.kind for f in decision.ambiguity_flags}
    assert AmbiguityKind.NO_PAYMENT_EVIDENCE in flag_kinds
    assert AmbiguityKind.DEFAULTED_TO_OTHER_TOUCHPOINTS in flag_kinds


def test_unresolved_channel_flag_fires() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel=None,
        strength=Strength.STRONG,
    )
    decision = classify_dialog_state(build_dialog_state((ev,)))
    # Winner is 0024 (default), but the unresolved-channel flag still fires.
    assert any(
        f.kind == AmbiguityKind.UNRESOLVED_CHANNEL
        for f in decision.ambiguity_flags
    )


# ---------------------------------------------------------------------------
# Decision trace + reasoning
# ---------------------------------------------------------------------------


def test_decision_trace_includes_winner_step() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.STRONG,
    )
    decision = classify_dialog_state(build_dialog_state((ev,)))
    kinds = [s.kind for s in decision.decision_trace.steps]
    assert "candidates_generated" in kinds
    assert "all_15_scored" in kinds
    assert "candidates_ranked" in kinds
    assert "top_k_selected" in kinds
    assert "winner_selected" in kinds


def test_winner_carries_full_reasoning() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.BANK_CUSTOMER",
        strength=Strength.STRONG,
    )
    decision = classify_dialog_state(build_dialog_state((ev,)))
    assert decision.winner.is_winner
    assert decision.winner.reasoning
    # First reasoning line should describe the rule-class.
    assert "completion" in decision.winner.reasoning[0].lower()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_decision_is_deterministic_across_runs() -> None:
    text = _make_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "हाँ कल बैंक में जमा कर दूंगा"),
        ]
    )
    nt = normalize_text(text, source_file="x.txt")
    decision_1 = classify_dialog_state(build_dialog_state(extract_events(nt)))
    decision_2 = classify_dialog_state(build_dialog_state(extract_events(nt)))
    assert decision_1.disposition_code == decision_2.disposition_code
    assert decision_1.confidence == decision_2.confidence


# ---------------------------------------------------------------------------
# Real transcripts — semantic expectations
# ---------------------------------------------------------------------------


def test_real_F21449_classifies_as_advisor(transcript_paths) -> None:
    decision = classify_file(transcript_paths["F21449"])
    assert decision.disposition_code == "0022"
    assert decision.confidence > 0.70


def test_real_F21422_classifies_as_pickup(transcript_paths) -> None:
    decision = classify_file(transcript_paths["F21422"])
    assert decision.disposition_code == "0021"


def test_real_F21731E_classifies_as_si_ecs_future(transcript_paths) -> None:
    decision = classify_file(transcript_paths["F21731E"])
    assert decision.disposition_code == "0029"


def test_real_F21785O_classifies_as_assured_online_low_conf(
    transcript_paths,
) -> None:
    """The customer never uses a future verb — passive online flow.
    Disposition should be 0025 but confidence should be LOW."""
    decision = classify_file(transcript_paths["F21785O"])
    assert decision.disposition_code == "0025"
    assert decision.is_low_confidence
    assert any(
        f.kind == AmbiguityKind.PASSIVE_COMMITMENT_ONLY
        for f in decision.ambiguity_flags
    )


def test_real_F21731C_classifies_as_branch_not_cash_outlets(
    transcript_paths,
) -> None:
    """Filename label is 'Cash Outlets' but content is about branch."""
    decision = classify_file(transcript_paths["F21731C"])
    assert decision.disposition_code == "0023"


def test_real_F21589_classifies_as_submitted_via_bank(
    transcript_paths,
) -> None:
    decision = classify_file(transcript_paths["F21589"])
    assert decision.disposition_code == "0013"


# ---------------------------------------------------------------------------
# JSON serialisation round-trip
# ---------------------------------------------------------------------------


def test_decision_to_dict_is_json_serialisable(transcript_paths) -> None:
    import json

    for key in ("F21449", "F21422", "F21731E", "F21785O", "F21589"):
        decision = classify_file(transcript_paths[key])
        blob = json.dumps(decision.to_dict(), ensure_ascii=False)
        loaded = json.loads(blob)
        assert loaded["disposition_code"] == decision.disposition_code
        assert "candidates" in loaded
        assert "all_scores" in loaded
        assert len(loaded["all_scores"]) == 15
        assert "top_candidates" in loaded
        assert "decision_trace" in loaded


def test_all_15_scored_for_every_real_fixture(transcript_paths) -> None:
    expected = {
        "F21449": "0022",
        "F21422": "0021",
        "F21731E": "0029",
        "F21785O": "0025",
        "F21731C": "0023",
        "F21589": "0013",
    }
    for key, expected_code in expected.items():
        decision = classify_file(transcript_paths[key])
        scores = [c.confidence.score for c in decision.all_scores]
        assert len(decision.all_scores) == 15
        assert tuple(c.code for c in decision.all_scores) != DISPOSITION_CODES
        assert scores == sorted(scores, reverse=True)
        assert tuple(c.rank for c in decision.all_scores) == tuple(range(1, 16))
        assert decision.disposition_code == expected_code
        for c in decision.all_scores:
            if not c.supporting_event_ids:
                assert c.confidence.score <= PRIOR_TUNING.max_ceiling


def test_top_k_defaults_to_three() -> None:
    ev = _ev(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
        strength=Strength.STRONG,
    )
    decision = classify_dialog_state(build_dialog_state((ev,)))
    assert len(decision.top_candidates) == 3
    assert [c.rank for c in decision.top_candidates] == [1, 2, 3]


def test_long_transcript_smoke(tmp_path) -> None:
    turns = []
    for i in range(200):
        if i == 150:
            turns.append(("Speaker B", "haan madam kal bank mein jama kar dunga"))
        elif i % 2 == 0:
            turns.append(("Speaker A", "policy renewal premium reminder"))
        else:
            turns.append(("Speaker B", "ji madam"))
    path = tmp_path / "long_call.txt"
    path.write_text(_make_transcript(turns), encoding="utf-8")

    start = time.perf_counter()
    decision = classify_file(str(path))
    elapsed = time.perf_counter() - start

    assert decision.disposition_code in DISPOSITION_CODES
    assert len(decision.all_scores) == 15
    assert elapsed < 5.0


# ---------------------------------------------------------------------------
# All 15 dispositions: synthetic coverage
# ---------------------------------------------------------------------------


def _synthetic_decision(channel, aspect, event_type, actor=Actor.CUSTOMER):
    ev = _ev(
        event_type=event_type,
        aspect=aspect,
        channel=channel,
        actor=actor,
        strength=Strength.STRONG,
    )
    return classify_dialog_state(build_dialog_state((ev,)))


def test_all_15_dispositions_have_a_classifiable_event_pattern() -> None:
    """Each disposition code must be reachable from at least one event
    pattern through the mapper. Confirms the table is complete."""
    cases = {
        "0011": _synthetic_decision(
            "CHANNEL.ADVISOR_OWN",
            Aspect.PAST,
            EventType.PAYMENT_COMPLETED,
            actor=Actor.ADVISOR,
        ),
        "0012": _synthetic_decision(
            "CHANNEL.BRANCH_GC", Aspect.PAST, EventType.PAYMENT_COMPLETED
        ),
        "0013": _synthetic_decision(
            "CHANNEL.BANK_CUSTOMER", Aspect.PAST, EventType.PAYMENT_COMPLETED
        ),
        "0014": _synthetic_decision(
            "CHANNEL.ONLINE_LINK", Aspect.PAST, EventType.PAYMENT_COMPLETED
        ),
        "0015": _synthetic_decision(
            "CHANNEL.CASH_OUTLET", Aspect.PAST, EventType.PAYMENT_COMPLETED
        ),
        "0016": _synthetic_decision(
            "CHANNEL.GCLI_REP_OTHER",
            Aspect.PAST,
            EventType.PAYMENT_COMPLETED,
            actor=Actor.GCLI_REP,
        ),
        "0017": _synthetic_decision(
            "CHANNEL.OTHER_TOUCHPOINT",
            Aspect.PAST,
            EventType.PAYMENT_COMPLETED,
        ),
        "0018": _synthetic_decision(
            "CHANNEL.SI_ECS", Aspect.PAST, EventType.PAYMENT_COMPLETED
        ),
        "0021": _synthetic_decision(
            "CHANNEL.PICKUP", Aspect.FUTURE, EventType.PICKUP_ACCEPT
        ),
        "0022": _synthetic_decision(
            "CHANNEL.ADVISOR_OWN",
            Aspect.FUTURE,
            EventType.PAYMENT_COMMITMENT,
            actor=Actor.ADVISOR,
        ),
        "0023": _synthetic_decision(
            "CHANNEL.BRANCH_GC", Aspect.FUTURE, EventType.PAYMENT_COMMITMENT
        ),
        "0024": _synthetic_decision(
            "CHANNEL.BANK_CUSTOMER",
            Aspect.FUTURE,
            EventType.PAYMENT_COMMITMENT,
        ),
        "0025": _synthetic_decision(
            "CHANNEL.ONLINE_LINK",
            Aspect.FUTURE,
            EventType.PAYMENT_COMMITMENT,
        ),
        "0026": _synthetic_decision(
            "CHANNEL.CASH_OUTLET",
            Aspect.FUTURE,
            EventType.PAYMENT_COMMITMENT,
        ),
        "0029": _synthetic_decision(
            "CHANNEL.SI_ECS",
            Aspect.FUTURE,
            EventType.PAYMENT_COMMITMENT,
        ),
    }
    for code, decision in cases.items():
        assert decision.disposition_code == code, (
            f"expected {code}, got {decision.disposition_code} "
            f"for {decision.winner.supporting_channels}"
        )
