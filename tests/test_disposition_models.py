"""Tests for disposition_models — catalogue and mapping table invariants."""

from __future__ import annotations

import json

from nlp_engine.disposition.disposition_models import (
    ASSURED_FAMILY,
    DISPOSITION_CATALOG,
    DispositionCandidate,
    DispositionCode,
    FinalDispositionDecision,
    MAPPING_RULES,
    MappingRule,
    SUBMITTED_FAMILY,
    AmbiguityFlag,
    AmbiguityKind,
    ConfidenceAdjustment,
    ConfidenceBreakdown,
    DecisionStep,
    DecisionTrace,
    disposition_name,
    family_for_code,
    find_mapping_rule,
)
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SemanticEvent,
    Strength,
)
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _mk_event(
    *,
    event_type: EventType = EventType.PAYMENT_COMMITMENT,
    channel=None,
    aspect: Aspect = Aspect.FUTURE,
    actor: Actor = Actor.CUSTOMER,
) -> SemanticEvent:
    return SemanticEvent(
        event_id=0,
        event_type=event_type,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=actor,
        source_turn_index=0,
        source_text="",
        canonical_tokens_used=(),
        aspect=aspect,
        channel=channel,
        strength=Strength.MEDIUM,
    )


# ---------------------------------------------------------------------------
# Catalogue invariants
# ---------------------------------------------------------------------------


def test_catalog_covers_all_codes_in_enum() -> None:
    enum_codes = {c.value for c in DispositionCode}
    catalog_codes = set(DISPOSITION_CATALOG.keys())
    assert enum_codes == catalog_codes


def test_catalog_keys_match_families() -> None:
    assert set(SUBMITTED_FAMILY).issubset(set(DISPOSITION_CATALOG.keys()))
    assert set(ASSURED_FAMILY).issubset(set(DISPOSITION_CATALOG.keys()))
    assert set(SUBMITTED_FAMILY) & set(ASSURED_FAMILY) == set()


def test_disposition_name_lookup() -> None:
    assert disposition_name("0013") == "Submitted Via Bank"
    assert disposition_name("0025") == "Assured to pay via Online"
    assert disposition_name("9999") == "<unknown>"


def test_family_for_code() -> None:
    assert family_for_code("0013") == "SUBMITTED"
    assert family_for_code("0025") == "ASSURED"
    assert family_for_code("9999") == "UNKNOWN"


# ---------------------------------------------------------------------------
# Mapping table invariants
# ---------------------------------------------------------------------------


def test_every_catalog_code_has_at_least_one_rule() -> None:
    rule_codes = {r.code for r in MAPPING_RULES}
    missing = set(DISPOSITION_CATALOG.keys()) - rule_codes
    assert not missing, f"missing rules for {missing}"


def test_rule_table_aspect_is_consistent_with_family() -> None:
    """Submitted-family rules must require PAST aspect (except pickup);
    Assured-family rules must require FUTURE (except pickup, which is
    aspect-less)."""
    for r in MAPPING_RULES:
        if r.code in SUBMITTED_FAMILY:
            assert r.aspect == Aspect.PAST, (
                f"submitted rule {r.code} has aspect={r.aspect}"
            )
        elif r.code in ASSURED_FAMILY and r.code != "0021":
            assert r.aspect == Aspect.FUTURE, (
                f"assured rule {r.code} has aspect={r.aspect}"
            )


def test_pickup_rule_does_not_require_aspect() -> None:
    pickup = [r for r in MAPPING_RULES if r.code == "0021"]
    assert pickup
    assert all(r.aspect is None for r in pickup)


def test_advisor_rules_require_actor_advisor() -> None:
    for r in MAPPING_RULES:
        if r.code in ("0011", "0022"):
            assert r.actor == Actor.ADVISOR, (
                f"{r.code} should require actor=ADVISOR"
            )


# ---------------------------------------------------------------------------
# Rule lookup behaviour
# ---------------------------------------------------------------------------


def test_find_rule_for_bank_payment_completed() -> None:
    ev = _mk_event(
        event_type=EventType.PAYMENT_COMPLETED,
        aspect=Aspect.PAST,
        channel="CHANNEL.BANK_CUSTOMER",
    )
    rule = find_mapping_rule(ev)
    assert rule is not None
    assert rule.code == "0013"


def test_find_rule_for_online_link_commitment() -> None:
    ev = _mk_event(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
    )
    rule = find_mapping_rule(ev)
    assert rule is not None
    assert rule.code == "0025"


def test_find_rule_for_pickup_accept() -> None:
    ev = _mk_event(
        event_type=EventType.PICKUP_ACCEPT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.PICKUP",
    )
    rule = find_mapping_rule(ev)
    assert rule is not None
    assert rule.code == "0021"


def test_find_rule_for_advisor_commitment_only_matches_with_actor() -> None:
    ev_with_actor = _mk_event(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ADVISOR_OWN",
        actor=Actor.ADVISOR,
    )
    rule = find_mapping_rule(ev_with_actor)
    assert rule is not None
    assert rule.code == "0022"

    ev_wrong_actor = _mk_event(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ADVISOR_OWN",
        actor=Actor.CUSTOMER,
    )
    assert find_mapping_rule(ev_wrong_actor) is None


def test_find_rule_returns_none_for_unresolved_channel() -> None:
    ev = _mk_event(
        event_type=EventType.PAYMENT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel=None,
    )
    assert find_mapping_rule(ev) is None


def test_find_rule_for_soft_commitment_online_maps_to_0025() -> None:
    ev = _mk_event(
        event_type=EventType.SOFT_COMMITMENT,
        aspect=Aspect.FUTURE,
        channel="CHANNEL.ONLINE_LINK",
    )
    rule = find_mapping_rule(ev)
    assert rule is not None
    assert rule.code == "0025"


# ---------------------------------------------------------------------------
# Frozen dataclass + JSON round-trip
# ---------------------------------------------------------------------------


def test_disposition_candidate_to_dict_roundtrips() -> None:
    cand = DispositionCandidate(
        code="0025",
        name="Assured to pay via Online",
        family="ASSURED",
        supporting_event_ids=(7,),
        supporting_channels=("CHANNEL.ONLINE_LINK",),
        rule_notes="Customer will pay online.",
        reasoning=("Strong future commitment.", "Online channel resolved."),
        confidence=ConfidenceBreakdown(
            base=0.85,
            adjustments=(
                ConfidenceAdjustment(0.05, "Customer-originated event."),
            ),
            score=0.90,
        ),
        is_winner=True,
    )
    d = cand.to_dict()
    loaded = json.loads(json.dumps(d, ensure_ascii=False))
    assert loaded["code"] == "0025"
    assert loaded["confidence"]["score"] == 0.90
    assert loaded["is_winner"] is True


def test_final_decision_serialises_cleanly() -> None:
    cand = DispositionCandidate(
        code="0013",
        name="Submitted Via Bank",
        family="SUBMITTED",
        supporting_event_ids=(1,),
        supporting_channels=("CHANNEL.BANK_CUSTOMER",),
        rule_notes="",
        reasoning=("Past completion.",),
        confidence=ConfidenceBreakdown(
            base=0.85, adjustments=(), score=0.85
        ),
        is_winner=True,
    )
    decision = FinalDispositionDecision(
        disposition_code="0013",
        disposition_name="Submitted Via Bank",
        confidence=0.85,
        candidates=(cand,),
        decision_trace=DecisionTrace(
            steps=(
                DecisionStep(
                    kind="winner_selected",
                    detail="Winner: 0013.",
                    event_ids=(1,),
                ),
            )
        ),
        ambiguity_flags=(
            AmbiguityFlag(
                kind=AmbiguityKind.CHANNEL_SWITCH_DETECTED,
                note="example",
            ),
        ),
        winner=cand,
    )
    blob = json.dumps(decision.to_dict(), ensure_ascii=False)
    loaded = json.loads(blob)
    assert loaded["disposition_code"] == "0013"
    assert loaded["candidates"][0]["is_winner"] is True
    assert loaded["ambiguity_flags"][0]["kind"] == "channel_switch_detected"
