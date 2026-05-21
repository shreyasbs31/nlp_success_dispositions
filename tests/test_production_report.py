"""Tests for the production NLP debug report contract."""

from __future__ import annotations

import json

from nlp_engine.disposition.disposition_models import DISPOSITION_CODES
from nlp_engine.disposition.reporting import build_nlp_debug_report


def test_report_contains_required_top_level_keys(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"])

    assert set(report) == {
        "pipeline_metadata",
        "speaker_role_debug",
        "semantic_events_debug",
        "dialog_state_debug",
        "all_raw_scores",
        "candidate_dispositions",
        "final_disposition",
        "analysis_trace",
    }


def test_all_15_scores_include_explanations(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"])
    scores = report["all_raw_scores"]

    assert len(scores) == 15
    assert {score["code"] for score in scores} == set(DISPOSITION_CODES)
    for score in scores:
        assert isinstance(score["confidence"], float)
        assert "base_score" in score
        assert "confidence_adjustments" in score
        assert "confidence_breakdown" in score
        assert "reasoning" in score
        assert "rank" in score
        assert "rule_notes" in score


def test_candidate_dispositions_respect_top_k(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"], top_k=5)

    assert report["pipeline_metadata"]["top_k"] == 5
    assert len(report["candidate_dispositions"]) == 5
    assert [c["rank"] for c in report["candidate_dispositions"]] == [1, 2, 3, 4, 5]


def test_speaker_role_debug_includes_every_speaker_label(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"])
    debug = report["speaker_role_debug"]

    assert {"Speaker A", "Speaker B"}.issubset(debug)
    for label, info in debug.items():
        assert info["speaker_label"] == label
        assert info["role"] in {"AGENT", "CUSTOMER", "UNKNOWN"}
        assert "confidence" in info
        assert "total_turns" in info
        assert "agent_anchor_hits" in info
        assert "anchor_evidence" in info


def test_semantic_events_include_source_text_and_evidence_spans(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"])
    events = report["semantic_events_debug"]

    assert events
    assert any(event["evidence_spans"] for event in events)
    for event in events:
        assert "source_text" in event
        assert "source_raw_text" in event
        assert "evidence_spans" in event
        for span in event["evidence_spans"]:
            assert "canonical" in span
            assert "surface" in span
            assert "start" in span
            assert "end" in span
            assert "text_span" in span


def test_report_is_json_round_trippable(transcript_paths) -> None:
    report = build_nlp_debug_report(transcript_paths["F21589"])

    encoded = json.dumps(report, ensure_ascii=False)
    decoded = json.loads(encoded)

    assert decoded["final_disposition"]["code"] == report["final_disposition"]["code"]
    assert len(decoded["all_raw_scores"]) == 15
