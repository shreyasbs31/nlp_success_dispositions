"""Tests for event_extractor — both synthetic and real-transcript cases."""

from __future__ import annotations

from typing import List

from nlp_engine.semantics.event_extractor import extract_events
from nlp_engine.semantics.event_models import (
    Actor,
    Aspect,
    EventType,
    SemanticEvent,
    Strength,
)
from nlp_engine.preprocessing.normalize import normalize_file, normalize_text
from nlp_engine.preprocessing.speaker_role import SpeakerRole


def _build_transcript(turns_text: List[tuple]) -> str:
    """Compose a minimal Deepgram-style transcript from (speaker, text) pairs."""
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
    body_lines = []
    for i, (speaker, text) in enumerate(turns_text):
        start = i * 5.0
        end = start + 5.0
        body_lines.append(
            f"[{int(start // 60):02d}:{start % 60:06.3f} --> "
            f"{int(end // 60):02d}:{end % 60:06.3f}] "
            f"{speaker} conf=0.9:"
        )
        body_lines.append(f"  {text}")
        body_lines.append("")
    return header + "\n".join(body_lines)


# ---------------------------------------------------------------------------
# Tense extraction
# ---------------------------------------------------------------------------


def test_customer_past_perfective_emits_payment_completed() -> None:
    """Customer says they already paid via cheque at their bank."""
    text = _build_transcript(
        [
            (
                "Speaker A",
                "इंटरनल ट्रेनिंग quality purpose के लिए call रिकॉर्ड हो रहा है",
            ),
            (
                "Speaker B",
                "हाँ मैंने कल चेक से बैंक में जमा कर दिया है",
            ),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    completed = [e for e in events if e.event_type == EventType.PAYMENT_COMPLETED]
    assert len(completed) >= 1
    e = completed[0]
    assert e.speaker_role == SpeakerRole.CUSTOMER
    assert e.aspect == Aspect.PAST
    assert e.channel == "CHANNEL.BANK_CUSTOMER"
    assert e.instrument == "INSTRUMENT.CHEQUE"


def test_customer_future_first_person_emits_payment_commitment() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "हाँ कल बैंक में जमा कर दूंगा"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    commits = [e for e in events if e.event_type == EventType.PAYMENT_COMMITMENT]
    assert len(commits) == 1
    e = commits[0]
    assert e.aspect == Aspect.FUTURE
    assert e.channel == "CHANNEL.BANK_CUSTOMER"
    assert e.time_anchor is not None
    assert e.time_anchor.canonical == "TIME.TOMORROW_OR_YESTERDAY"


def test_intensity_strong_promotes_commitment_strength() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "हर हाल में कल जमा कर दूंगा"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    commits = [
        e
        for e in extract_events(nt)
        if e.event_type == EventType.PAYMENT_COMMITMENT
    ]
    assert len(commits) >= 1
    assert commits[0].strength == Strength.STRONG


def test_weak_future_verb_emits_soft_commitment() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "कोशिश करूँगा कि कल कर दूं"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    # Either a soft-commitment fires alone, or both fire and one is WEAK.
    weakish = [
        e
        for e in events
        if e.event_type
        in (EventType.SOFT_COMMITMENT, EventType.PAYMENT_COMMITMENT)
    ]
    assert weakish
    # No event should be STRONG for "koshish karunga".
    assert all(e.strength != Strength.STRONG for e in weakish)


def test_habitual_fetch_does_not_become_commitment() -> None:
    """'ले जाता है' is HABITUAL, not a future commitment."""
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "मेरा एजेंट है, वो मेरे पास से ले जाता है"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    commits = [
        e
        for e in events
        if e.event_type
        in (EventType.PAYMENT_COMMITMENT, EventType.SOFT_COMMITMENT)
    ]
    # No commitment should fire from FETCH.HABITUAL alone.
    assert not any(
        "FETCH.HABITUAL" in e.canonical_tokens_used for e in commits
    )


# ---------------------------------------------------------------------------
# Advisor proxy
# ---------------------------------------------------------------------------


def test_advisor_proxy_via_call_future_with_advisor_own_channel() -> None:
    """Customer says 'मेरा एजेंट है उसको बुला लूँगा' — the
    longest-match canonicaliser emits CHANNEL.ADVISOR_OWN. The rule
    must recognise that as advisor context."""
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            (
                "Speaker B",
                "हाँ मेरा वो एजेंट है उसको ही में बुला लूँगा 2 दिन में",
            ),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    proxy = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.actor == Actor.ADVISOR
    ]
    assert len(proxy) >= 1
    e = proxy[0]
    assert e.channel == "CHANNEL.ADVISOR_OWN"
    assert e.aspect == Aspect.FUTURE


def test_advisor_proxy_carries_across_turns() -> None:
    """An earlier customer turn establishes advisor context; a later
    customer turn with INSTRUCT.FUTURE inherits it."""
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "मेरा वो एजेंट है"),
            ("Speaker A", "ओके"),
            ("Speaker B", "मैं उसको बोल दूंगा 2 दिन में"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    proxy = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.actor == Actor.ADVISOR
    ]
    assert len(proxy) >= 1


# ---------------------------------------------------------------------------
# Pickup flow
# ---------------------------------------------------------------------------


def test_pickup_offer_and_accept_binding() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker A", "ठीक है, हम पिकअप करवा देती हूँ चेक लेकर जायेगा"),
            (
                "Speaker B",
                "हाँ आज की डेट में भेज दीजिये किसी को मैं चेक दे दूंगा",
            ),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    offers = [e for e in events if e.event_type == EventType.PICKUP_OFFER]
    accepts = [e for e in events if e.event_type == EventType.PICKUP_ACCEPT]
    assert offers and accepts
    # Accept must bind to offer.
    assert offers[0].event_id in accepts[0].bound_event_ids
    assert accepts[0].channel == "CHANNEL.PICKUP"
    assert accepts[0].aspect == Aspect.FUTURE


# ---------------------------------------------------------------------------
# Online flow + passive commitment
# ---------------------------------------------------------------------------


def test_passive_commitment_promotion_after_agent_link_sent() -> None:
    """Agent sends link; customer says only 'ठीक है' → SOFT_COMMITMENT."""
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker A", "मैं आपको लिंक भेज देती हूँ 24 घंटे के अंदर"),
            ("Speaker B", "ठीक है"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    soft = [
        e
        for e in events
        if e.event_type == EventType.SOFT_COMMITMENT
        and e.channel == "CHANNEL.ONLINE_LINK"
    ]
    assert soft, [e.event_type.value for e in events]
    assert soft[0].strength == Strength.VERY_WEAK


# ---------------------------------------------------------------------------
# Channel refusal
# ---------------------------------------------------------------------------


def test_explicit_channel_refusal_emits_event() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "मैं ऑनलाइन नहीं चलाता हूँ"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    refusals = [e for e in events if e.event_type == EventType.CHANNEL_REFUSAL]
    assert len(refusals) == 1
    assert refusals[0].channel == "CHANNEL.ONLINE_GENERIC"
    assert refusals[0].strength == Strength.STRONG


def test_negate_in_customer_turn_blocks_agent_channel_inheritance() -> None:
    """Agent prompts ONLINE; customer says 'नहीं नहीं कैश पेमेंट करे
    आज शाम को हो जायेगा'. We must NOT inherit ONLINE from the agent
    when the customer turn contains NEGATE."""
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker A", "क्या आप ऑनलाइन माध्यम से करेंगे"),
            (
                "Speaker B",
                "नहीं नहीं नहीं कैश कैश पेमेंट करे हाँ आज शाम को हो जायेगा",
            ),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    commits = [e for e in events if e.event_type == EventType.PAYMENT_COMMITMENT]
    assert commits
    assert all(
        e.channel != "CHANNEL.ONLINE_GENERIC" for e in commits
    ), f"unexpected ONLINE inheritance: {[e.channel for e in commits]}"


# ---------------------------------------------------------------------------
# SI-ECS framing
# ---------------------------------------------------------------------------


def test_si_ecs_active_frame_emitted() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker A", "आपका auto debit active है"),
            ("Speaker B", "हाँ बैलेंस मेंटेन रखूंगा"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events = extract_events(nt)
    si_frames = [e for e in events if e.event_type == EventType.SI_ECS_FRAME]
    assert si_frames
    # Customer-side fund-available implicit commitment must also fire.
    si_commits = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.channel == "CHANNEL.SI_ECS"
        and e.speaker_role == SpeakerRole.CUSTOMER
    ]
    assert si_commits


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_extraction_is_deterministic_across_runs() -> None:
    text = _build_transcript(
        [
            ("Speaker A", "internal training quality purpose"),
            ("Speaker B", "हाँ कल बैंक में जमा कर दूंगा"),
        ]
    )
    nt = normalize_text(text, source_file="t.txt")
    events_1 = [e.to_dict() for e in extract_events(nt)]
    events_2 = [e.to_dict() for e in extract_events(nt)]
    assert events_1 == events_2


# ---------------------------------------------------------------------------
# Real transcripts — pipeline-level expectations
# ---------------------------------------------------------------------------


def test_real_F21449_emits_advisor_commitment(transcript_paths) -> None:
    nt = normalize_file(transcript_paths["F21449"])
    events = extract_events(nt)
    proxy = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.actor == Actor.ADVISOR
    ]
    assert proxy, [
        (e.event_type.value, e.actor.value, e.channel) for e in events
    ]


def test_real_F21422_emits_pickup_offer_and_accept(transcript_paths) -> None:
    nt = normalize_file(transcript_paths["F21422"])
    events = extract_events(nt)
    assert any(e.event_type == EventType.PICKUP_OFFER for e in events)
    assert any(e.event_type == EventType.PICKUP_ACCEPT for e in events)


def test_real_F21785O_has_link_sent_and_passive_online(transcript_paths) -> None:
    nt = normalize_file(transcript_paths["F21785O"])
    events = extract_events(nt)
    link_sent = [e for e in events if e.event_type == EventType.LINK_SENT]
    soft_online = [
        e
        for e in events
        if e.event_type == EventType.SOFT_COMMITMENT
        and e.channel == "CHANNEL.ONLINE_LINK"
    ]
    assert link_sent
    assert soft_online


def test_real_F21731C_records_online_refusal_and_branch_commitment(
    transcript_paths,
) -> None:
    nt = normalize_file(transcript_paths["F21731C"])
    events = extract_events(nt)
    refusals = [
        e
        for e in events
        if e.event_type == EventType.CHANNEL_REFUSAL
        and e.channel == "CHANNEL.ONLINE_GENERIC"
    ]
    branch_commits = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.channel == "CHANNEL.BRANCH_GC"
    ]
    assert refusals
    assert branch_commits


def test_real_F21731E_emits_si_ecs_evidence(transcript_paths) -> None:
    nt = normalize_file(transcript_paths["F21731E"])
    events = extract_events(nt)
    assert any(e.event_type == EventType.SI_ECS_FRAME for e in events)
    si_commits = [
        e
        for e in events
        if e.event_type == EventType.PAYMENT_COMMITMENT
        and e.channel == "CHANNEL.SI_ECS"
    ]
    assert si_commits


def test_real_F21589_emits_completion_at_bank(transcript_paths) -> None:
    """F21589 customer says 'किया है कल' near agent's bank prompt."""
    nt = normalize_file(transcript_paths["F21589"])
    events = extract_events(nt)
    completed = [
        e for e in events if e.event_type == EventType.PAYMENT_COMPLETED
    ]
    assert completed
    # At least one completion should resolve channel to BANK_CUSTOMER
    # (inherited from the agent's preceding turn).
    assert any(e.channel == "CHANNEL.BANK_CUSTOMER" for e in completed)
