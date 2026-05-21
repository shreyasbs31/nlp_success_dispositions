"""Tests for transcript_io.py — parsing the Deepgram .txt format."""

from __future__ import annotations

from nlp_engine.preprocessing.transcript_io import (
    parse_transcript_file,
    parse_transcript_text,
)


SAMPLE_TRANSCRIPT = """\
======================================================================
Account: Committed To Pay_Due Campaign
Call: Due_Test
File: Due_Test.wav
Transcript ID: 0000-0000
Language: hi
Duration: 0m 30s
Confidence: 0.9
======================================================================

--- Speaker Transcript ---

[00:01.000 --> 00:05.000] Speaker A conf=0.95:
  hello good morning

[00:05.500 --> 00:10.000] Speaker B conf=0.90:
  जी सर बताइए
  आगे क्या है

--- Detected Entities ---

  [00:02.500] person_name          -> someone

--- Topic Categories (IAB) ---

  PersonalFinance>Insurance        0.500
"""


def test_metadata_parses() -> None:
    parsed = parse_transcript_text(SAMPLE_TRANSCRIPT, source_file="x.txt")
    assert parsed.metadata.account == "Committed To Pay_Due Campaign"
    assert parsed.metadata.language == "hi"
    assert parsed.metadata.duration == "0m 30s"
    assert parsed.metadata.asr_confidence == 0.9


def test_turns_parse_with_correct_times_and_text() -> None:
    parsed = parse_transcript_text(SAMPLE_TRANSCRIPT, source_file="x.txt")
    assert len(parsed.turns) == 2
    t0, t1 = parsed.turns
    assert t0.speaker_label == "Speaker A"
    assert t0.start_time == 1.0
    assert t0.end_time == 5.0
    assert t0.asr_confidence == 0.95
    assert t0.text == "hello good morning"
    assert t1.speaker_label == "Speaker B"
    # Multi-line body must be joined with single space.
    assert t1.text == "जी सर बताइए आगे क्या है"


def test_entities_parse() -> None:
    parsed = parse_transcript_text(SAMPLE_TRANSCRIPT, source_file="x.txt")
    assert len(parsed.detected_entities) == 1
    e = parsed.detected_entities[0]
    assert e.timestamp == 2.5
    assert e.entity_type == "person_name"
    assert e.value == "someone"


def test_iab_parses() -> None:
    parsed = parse_transcript_text(SAMPLE_TRANSCRIPT, source_file="x.txt")
    assert parsed.iab_categories == (("PersonalFinance>Insurance", 0.5),)


def test_parsed_transcript_has_no_filename_label_field() -> None:
    """We deliberately do not parse filename labels — the system classifies
    transcripts, not filenames. Ensure the field cannot return silently."""
    parsed = parse_transcript_text(SAMPLE_TRANSCRIPT, source_file="x.txt")
    assert not hasattr(parsed, "claimed_label")


def test_real_transcript_files_parse(transcript_paths: dict[str, str]) -> None:
    """All seven real transcripts must parse without errors and produce turns."""
    for code, path in transcript_paths.items():
        parsed = parse_transcript_file(path)
        assert parsed.turns, f"{code} produced zero turns"
        assert parsed.metadata.language is not None
