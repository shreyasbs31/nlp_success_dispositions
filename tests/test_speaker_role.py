"""Tests for speaker_role — AGENT/CUSTOMER inference.

We assert behaviours, not implementation details:
  * AGENT label assignment is robust to Speaker A/B label flips.
  * Real transcripts produce exactly one AGENT label.
  * UNKNOWN is returned when no agent jargon appears.
  * Evidence trail (anchor hits) is non-empty for AGENT.
"""

from __future__ import annotations

from nlp_engine.preprocessing.speaker_role import SpeakerRole, infer_speaker_roles
from nlp_engine.preprocessing.transcript_io import ParsedTurn, parse_transcript_file


def _mk_turn(idx: int, label: str, text: str) -> ParsedTurn:
    return ParsedTurn(
        turn_index=idx,
        speaker_label=label,
        start_time=float(idx),
        end_time=float(idx) + 1.0,
        asr_confidence=0.9,
        text=text,
        raw_text=text,
    )


def test_agent_label_inferred_when_speaker_b_is_agent() -> None:
    """When the AGENT happens to be labelled Speaker B, the inference
    must still pick Speaker B as AGENT."""
    turns = [
        _mk_turn(0, "Speaker A", "hello"),
        _mk_turn(
            1,
            "Speaker B",
            "good morning sir, मेरा एम्प्लोई आईडी है टू ऑन, call रिकॉर्ड किया जा रहा है",
        ),
        _mk_turn(2, "Speaker A", "जी ठीक है"),
    ]
    roles = infer_speaker_roles(turns)
    assert roles["Speaker B"].role == SpeakerRole.AGENT
    assert roles["Speaker A"].role == SpeakerRole.CUSTOMER


def test_agent_label_inferred_when_speaker_a_is_agent() -> None:
    turns = [
        _mk_turn(
            0,
            "Speaker A",
            "मैं जनराली सेंट्रल लाइफ इंशोरेंस कंपनी की तरफ से बात कर रहा हूँ. internal training and quality purpose के लिए call रिकॉर्ड हो रहा है.",
        ),
        _mk_turn(1, "Speaker B", "हाँ बताइए"),
    ]
    roles = infer_speaker_roles(turns)
    assert roles["Speaker A"].role == SpeakerRole.AGENT
    assert roles["Speaker B"].role == SpeakerRole.CUSTOMER


def test_unknown_when_no_anchors_fire() -> None:
    turns = [
        _mk_turn(0, "Speaker A", "हाँ"),
        _mk_turn(1, "Speaker B", "ठीक है"),
    ]
    roles = infer_speaker_roles(turns)
    assert roles["Speaker A"].role == SpeakerRole.UNKNOWN
    assert roles["Speaker B"].role == SpeakerRole.UNKNOWN
    assert roles["Speaker A"].confidence == 0.0


def test_three_speaker_call_handles_extra_party_as_customer() -> None:
    turns = [
        _mk_turn(0, "Speaker A", "internal training and quality purpose"),
        _mk_turn(1, "Speaker B", "हाँ"),
        _mk_turn(2, "Speaker C", "जी"),
    ]
    roles = infer_speaker_roles(turns)
    assert roles["Speaker A"].role == SpeakerRole.AGENT
    assert roles["Speaker B"].role == SpeakerRole.CUSTOMER
    assert roles["Speaker C"].role == SpeakerRole.CUSTOMER


def test_evidence_trail_is_populated_for_agent() -> None:
    turns = [
        _mk_turn(0, "Speaker A", "नमस्ते, मेरा एम्प्लोई आईडी है टू ऑन, सर्वे पार्टनर मडालिया"),
        _mk_turn(1, "Speaker B", "जी"),
    ]
    roles = infer_speaker_roles(turns)
    evidence = roles["Speaker A"].evidence
    anchors = {h.anchor for h in evidence}
    assert "एम्प्लोई आईडी" in anchors
    assert "सर्वे पार्टनर" in anchors or "मडालिया" in anchors


def test_each_real_transcript_has_exactly_one_agent(
    transcript_paths: dict[str, str],
) -> None:
    for code, path in transcript_paths.items():
        parsed = parse_transcript_file(path)
        roles = infer_speaker_roles(parsed.turns)
        agents = [lbl for lbl, a in roles.items() if a.role == SpeakerRole.AGENT]
        assert len(agents) == 1, (
            f"{code}: expected exactly 1 AGENT, got {len(agents)} ({agents})"
        )


def test_real_transcripts_agent_assignment_is_data_driven(
    transcript_paths: dict[str, str],
) -> None:
    """Phase 1 finding §1.1: across the 7 files, the AGENT is sometimes
    Speaker A and sometimes Speaker B. We expect a mix in our outputs."""
    speaker_for_agent: list[str] = []
    from nlp_engine.preprocessing.transcript_io import parse_transcript_file
    for code, path in transcript_paths.items():
        parsed = parse_transcript_file(path)
        roles = infer_speaker_roles(parsed.turns)
        agent_label = next(
            lbl for lbl, a in roles.items() if a.role == SpeakerRole.AGENT
        )
        speaker_for_agent.append(agent_label)
    # We should see both labels at least once across the 7 transcripts.
    assert "Speaker A" in speaker_for_agent
    assert "Speaker B" in speaker_for_agent
