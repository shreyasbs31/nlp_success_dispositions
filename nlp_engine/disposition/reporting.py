"""Production debug report for NLP-only disposition classification.

The report builder is intentionally a thin serialization layer over the
existing deterministic pipeline:

    normalize_file -> extract_events -> build_dialog_state -> classify_dialog_state

It does not score, rank, or select dispositions itself. That preserves
the core classifier behaviour while exposing the evidence needed for a
production handoff or downstream integration.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

from ..preprocessing.normalize import NormalizedTranscript, normalize_file
from ..semantics.dialog_state import build_dialog_state
from ..semantics.event_extractor import extract_events
from ..semantics.event_models import DialogState, SemanticEvent
from .decision_engine import classify_dialog_state
from .disposition_models import (
    DISPOSITION_CODES,
    DispositionCandidate,
    FinalDispositionDecision,
    disposition_group,
)


def build_nlp_debug_report(
    path: str,
    *,
    top_k: int = 3,
    min_score_threshold: float = 0.0,
) -> dict:
    """Run the NLP pipeline and return a schema-stable debug report.

    The returned dictionary is JSON serializable and intentionally avoids
    dumping full normalized turns because semantic events already carry
    the relevant source text and evidence spans.
    """
    transcript = normalize_file(path)
    events = extract_events(transcript)
    state = build_dialog_state(events)
    decision = classify_dialog_state(
        state, top_k=top_k, min_score_threshold=min_score_threshold
    )

    return {
        "pipeline_metadata": _pipeline_metadata(
            transcript,
            top_k=top_k,
            min_score_threshold=min_score_threshold,
        ),
        "speaker_role_debug": _speaker_role_debug(transcript),
        "semantic_events_debug": _semantic_events_debug(transcript, events),
        "dialog_state_debug": _dialog_state_debug(state),
        "all_raw_scores": [
            _candidate_to_report(c, min_score_threshold=min_score_threshold)
            for c in decision.all_scores
        ],
        "candidate_dispositions": [
            _candidate_to_report(c, min_score_threshold=min_score_threshold)
            for c in decision.top_candidates
        ],
        "final_disposition": _final_disposition(decision),
        "analysis_trace": _analysis_trace(
            transcript=transcript,
            events=events,
            state=state,
            decision=decision,
        ),
    }


def _pipeline_metadata(
    transcript: NormalizedTranscript,
    *,
    top_k: int,
    min_score_threshold: float,
) -> dict:
    return {
        "pipeline_version": _pipeline_version(),
        "source_file": transcript.source_file,
        "transcript_word_count": sum(
            len(turn.raw_text.split()) for turn in transcript.turns
        ),
        "transcript_speaker_count": len(transcript.role_assignments),
        "registered_disposition_codes": list(DISPOSITION_CODES),
        "top_k": top_k,
        "min_score_threshold": min_score_threshold,
    }


def _pipeline_version() -> str:
    # Import lazily to avoid package-initialization cycles.
    from .. import __version__

    return __version__


def _speaker_role_debug(transcript: NormalizedTranscript) -> dict:
    turns_by_index = {turn.turn_index: turn for turn in transcript.turns}
    out: Dict[str, dict] = {}
    for label, assignment in transcript.role_assignments.items():
        evidence = []
        for hit in assignment.evidence:
            turn = turns_by_index.get(hit.turn_index)
            text = turn.raw_text if turn else ""
            evidence.append(
                {
                    "turn_index": hit.turn_index,
                    "anchor": hit.anchor,
                    "start": hit.start,
                    "end": hit.end,
                    "text_span": _slice_text(text, hit.start, hit.end),
                }
            )
        out[label] = {
            "speaker_label": label,
            "role": assignment.role.value,
            "confidence": round(assignment.confidence, 4),
            "total_turns": assignment.total_turns,
            "agent_anchor_hits": assignment.agent_hits,
            "anchor_evidence": evidence,
        }
    return out


def _semantic_events_debug(
    transcript: NormalizedTranscript,
    events: Iterable[SemanticEvent],
) -> list:
    turns_by_index = {turn.turn_index: turn for turn in transcript.turns}
    out = []
    for event in events:
        event_dict = event.to_dict()
        source_turn = turns_by_index.get(event.source_turn_index)
        source_raw_text = source_turn.raw_text if source_turn else event.source_text
        event_dict["event_id"] = event.event_id
        event_dict["source_raw_text"] = source_raw_text
        event_dict["evidence_spans"] = [
            {
                **evidence,
                "text_span": _slice_text(
                    turns_by_index.get(evidence["turn_index"]).raw_text
                    if turns_by_index.get(evidence["turn_index"])
                    else "",
                    evidence["start"],
                    evidence["end"],
                ),
            }
            for evidence in event_dict["evidence"]
        ]
        out.append(event_dict)
    return out


def _dialog_state_debug(state: DialogState) -> dict:
    state_dict = state.to_dict()
    return {
        "channel_states": state_dict["channel_states"],
        "si_ecs_state": state_dict["si_ecs_state"],
        "pickup_state": state_dict["pickup_state"],
        "refused_channels": state_dict["refused_channels"],
        "latest_commitment_event_id": state_dict["latest_commitment_event_id"],
        "strongest_commitment_event_id": state_dict["strongest_commitment_event_id"],
        "latest_completion_event_id": state_dict["latest_completion_event_id"],
        "conflicts": state_dict["conflicts"],
        "temporal_anchors": state_dict["temporal_anchors"],
    }


def _candidate_to_report(
    candidate: DispositionCandidate,
    *,
    min_score_threshold: float,
) -> dict:
    candidate_dict = candidate.to_dict()
    confidence = candidate_dict["confidence"]
    return {
        "code": candidate_dict["code"],
        "name": candidate_dict["name"],
        "label": candidate_dict["label"],
        "family": candidate_dict["family"],
        "group": candidate_dict["group"],
        "rank": candidate_dict["rank"],
        "confidence": confidence["score"],
        "passed_threshold": confidence["score"] >= min_score_threshold,
        "base_score": confidence["base"],
        "confidence_adjustments": confidence["adjustments"],
        "confidence_breakdown": confidence,
        "rule_notes": candidate_dict["rule_notes"],
        "reasoning": candidate_dict["reasoning"],
        "supporting_event_ids": candidate_dict["supporting_event_ids"],
        "supporting_channels": candidate_dict["supporting_channels"],
        "is_winner": candidate_dict["is_winner"],
        "rejection_reason": candidate_dict["rejection_reason"],
    }


def _final_disposition(decision: FinalDispositionDecision) -> dict:
    winner = decision.winner
    return {
        "code": decision.disposition_code,
        "name": decision.disposition_name,
        "label": decision.disposition_name,
        "group": disposition_group(decision.disposition_code),
        "confidence": decision.confidence,
        "rank": winner.rank,
        "reason": _concise_reason(winner, decision),
        "supporting_event_ids": list(winner.supporting_event_ids),
        "supporting_channels": list(winner.supporting_channels),
        "ambiguity_flags": [
            {"kind": flag.kind.value, "note": flag.note}
            for flag in decision.ambiguity_flags
        ],
    }


def _concise_reason(
    winner: DispositionCandidate,
    decision: FinalDispositionDecision,
) -> str:
    if winner.reasoning:
        return winner.reasoning[0]
    for step in decision.decision_trace.steps:
        if step.kind == "winner_selected":
            return step.detail
    return "Highest ranked NLP disposition candidate selected."


def _analysis_trace(
    *,
    transcript: NormalizedTranscript,
    events: tuple[SemanticEvent, ...],
    state: DialogState,
    decision: FinalDispositionDecision,
) -> list:
    return [
        {
            "step": "parse_normalize_complete",
            "status": "complete",
            "turn_count": len(transcript.turns),
        },
        {
            "step": "speaker_roles_inferred",
            "status": "complete",
            "speaker_count": len(transcript.role_assignments),
        },
        {
            "step": "semantic_events_extracted",
            "status": "complete",
            "event_count": len(events),
        },
        {
            "step": "dialog_state_built",
            "status": "complete",
            "channel_count": len(state.channel_states),
            "conflict_count": len(state.conflicts),
        },
        {
            "step": "all_15_dispositions_scored",
            "status": "complete",
            "score_count": len(decision.all_scores),
        },
        {
            "step": "final_selected",
            "status": "complete",
            "disposition_code": decision.disposition_code,
            "confidence": decision.confidence,
        },
    ]


def _slice_text(text: str, start: Optional[int], end: Optional[int]) -> str:
    if start is None or end is None:
        return ""
    if start < 0 or end < start:
        return ""
    return text[start:end]
