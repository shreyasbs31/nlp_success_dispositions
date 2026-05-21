"""End-to-end tests for the orchestrator and NormalizedTranscript schema."""

from __future__ import annotations

import json

from nlp_engine.preprocessing.normalize import normalize_file, normalize_text, to_json
from nlp_engine.preprocessing.speaker_role import SpeakerRole


SAMPLE = """\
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

[00:00.000 --> 00:05.000] Speaker A conf=0.9:
  मैं जनराली सेंट्रल लाइफ इंशोरेंस कंपनी की तरफ से बात कर रहा हूँ
  internal training and quality purpose के लिए call रिकॉर्ड हो रहा है

[00:05.000 --> 00:10.000] Speaker B conf=0.9:
  हाँ कल जमा कर दूंगा
"""


def test_normalize_text_smoke() -> None:
    nt = normalize_text(SAMPLE, source_file="x.txt")
    assert len(nt.turns) == 2
    assert nt.metadata.language == "hi"


def test_normalized_transcript_has_no_label_fields() -> None:
    """The system does not consume filename labels. Make sure those
    fields don't reappear silently."""
    nt = normalize_text(SAMPLE, source_file="x.txt")
    for forbidden in ("claimed_label", "label_source", "label_dispute"):
        assert not hasattr(nt, forbidden), f"NormalizedTranscript should not have {forbidden}"


def test_speaker_role_propagates_to_turn() -> None:
    nt = normalize_text(SAMPLE, source_file="x.txt")
    t0, t1 = nt.turns
    assert t0.speaker_role == SpeakerRole.AGENT
    assert t1.speaker_role == SpeakerRole.CUSTOMER


def test_boilerplate_is_removed_in_cleaned_text() -> None:
    nt = normalize_text(SAMPLE, source_file="x.txt")
    t0 = nt.turns[0]
    assert "internal training" not in t0.cleaned_text.lower()
    # raw_text remains untouched.
    assert "internal training" in t0.raw_text.lower()


def test_canonical_tokens_contain_customer_future_commitment() -> None:
    nt = normalize_text(SAMPLE, source_file="x.txt")
    customer_cats = nt.customer_category_summary()
    assert customer_cats.get("VERB.PAYMENT.FUTURE", 0) >= 1
    assert customer_cats.get("TIME", 0) >= 1


def test_to_dict_is_json_serialisable() -> None:
    nt = normalize_text(SAMPLE, source_file="x.txt")
    blob = to_json(nt)
    parsed = json.loads(blob)
    assert isinstance(parsed["turns"], list)
    assert "summary" in parsed
    # Confirm the obsolete label keys are not in the JSON.
    for forbidden in ("claimed_label", "label_source", "label_dispute"):
        assert forbidden not in parsed, f"obsolete key {forbidden!r} surfaced"


# ---------------------------------------------------------------------------
# Real transcripts — spot checks of the pipeline on observed data
# ---------------------------------------------------------------------------


def test_real_transcript_F21422_pickup_signals(transcript_paths: dict[str, str]) -> None:
    """F21422 (Cheque Pickup) should contain:
      - pickup-imperative SEND_SOMEONE.IMPERATIVE on customer side
      - INSTRUMENT.CHEQUE on customer side
    """
    nt = normalize_file(transcript_paths["F21422"])
    customer_canonicals = {tok.canonical for tok in nt.customer_canonical_tokens()}
    assert "SEND_SOMEONE.IMPERATIVE" in customer_canonicals
    assert "INSTRUMENT.CHEQUE" in customer_canonicals


def test_real_transcript_F21449_advisor_proxy(transcript_paths: dict[str, str]) -> None:
    """F21449 (Assured To Pay To Advisor) should show advisor-proxy
    verbs from the customer."""
    nt = normalize_file(transcript_paths["F21449"])
    customer_canonicals = {tok.canonical for tok in nt.customer_canonical_tokens()}
    assert "CALL.FUTURE" in customer_canonicals
    assert "INSTRUCT.FUTURE" in customer_canonicals


def test_real_transcript_F21785O_online_setup(transcript_paths: dict[str, str]) -> None:
    """F21785O (Assured Via Online) — the link is the channel."""
    nt = normalize_file(transcript_paths["F21785O"])
    all_canonicals = {tok.canonical for tok in nt.all_canonical_tokens()}
    assert "CHANNEL.ONLINE_LINK" in all_canonicals
    assert "TIME.WITHIN_HOURS" in all_canonicals


def test_real_transcript_F21731E_si_ecs_frame(transcript_paths: dict[str, str]) -> None:
    """F21731E (SI-ECS Future) — agent establishes SI-ECS frame.

    In this transcript the agent never names the channel directly
    ("auto debit" / "SI" / "ECS" never appear). The framing is purely
    contextual: "active है" + "fund available है" + "DD पर premium
    होगा".  So we assert the FRAME signals, not CHANNEL.SI_ECS.
    """
    nt = normalize_file(transcript_paths["F21731E"])
    all_canonicals = {tok.canonical for tok in nt.all_canonical_tokens()}
    assert any(c.startswith("SI_ECS.") for c in all_canonicals), all_canonicals
    # A future commitment must also be present.
    assert any(c.endswith(".FUTURE") or c.endswith(".PLURAL") for c in all_canonicals)
    # And the DD/due-date time reference.
    assert "TIME.DUE_DATE" in all_canonicals


def test_real_transcript_F21731C_channel_refusal(transcript_paths: dict[str, str]) -> None:
    """F21731C: customer explicitly says 'main online नहीं चलाता हूँ'."""
    nt = normalize_file(transcript_paths["F21731C"])
    customer_canonicals = {tok.canonical for tok in nt.customer_canonical_tokens()}
    assert "REFUSE_CHANNEL.ONLINE" in customer_canonicals


def test_all_real_transcripts_round_trip_through_json(
    transcript_paths: dict[str, str],
) -> None:
    for code, path in transcript_paths.items():
        nt = normalize_file(path)
        blob = to_json(nt)
        loaded = json.loads(blob)
        assert loaded["summary"]["num_turns"] == len(nt.turns), code
