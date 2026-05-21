"""normalize — orchestrator + NormalizedTranscript schema.

This module is the **only** entry point downstream phases (event
extraction, disposition mapping, confidence scoring) should call.
It wires together:

    transcript_io  →  speaker_role  →  boilerplate  →  canonicalize

and exposes a single immutable, JSON-serialisable
``NormalizedTranscript`` value.

What is preserved
-----------------
At every stage we preserve the prior view:

  * ``ParsedTurn.text`` lives on as ``NormalizedTurn.raw_text``
  * boilerplate stripping produces ``cleaned_text`` AND keeps
    ``removed_spans`` for reversibility
  * canonicalisation produces ``canonical_tokens`` with offsets
    re-projected back into ``raw_text``

Raw text is never destroyed. Downstream rule code can always cite the
exact span in the original turn that triggered a decision.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .boilerplate import RemovedSpan, strip_boilerplate
from .canonicalize import CanonicalToken, canonicalize
from .speaker_role import (
    AnchorHit,
    RoleAssignment,
    SpeakerRole,
    infer_speaker_roles,
)
from .transcript_io import (
    ParsedTranscript,
    ParsedTurn,
    TranscriptMetadata,
    parse_transcript_file,
    parse_transcript_text,
)


# ---------------------------------------------------------------------------
# NormalizedTurn / NormalizedTranscript schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedTurn:
    """A single turn after role inference, boilerplate stripping, and
    canonicalisation.

    Offsets in ``canonical_tokens`` and ``removed_spans`` are into
    ``raw_text``, so a caller can always map any token back to the
    original utterance.
    """

    turn_index: int
    speaker_label: str
    speaker_role: SpeakerRole
    speaker_role_confidence: float
    start_time: float
    end_time: float
    asr_confidence: float
    raw_text: str
    cleaned_text: str
    canonical_tokens: Tuple[CanonicalToken, ...]
    removed_spans: Tuple[RemovedSpan, ...]

    def canonical_category_counts(self) -> Counter:
        return Counter(t.category for t in self.canonical_tokens)

    def has_canonical(self, canonical_name: str) -> bool:
        return any(t.canonical == canonical_name for t in self.canonical_tokens)

    def has_category(self, category_prefix: str) -> bool:
        return any(t.category.startswith(category_prefix) for t in self.canonical_tokens)


@dataclass(frozen=True)
class NormalizedTranscript:
    source_file: str
    metadata: TranscriptMetadata
    role_assignments: Dict[str, RoleAssignment]
    turns: Tuple[NormalizedTurn, ...]

    # -- views ------------------------------------------------------------

    def agent_turns(self) -> Tuple[NormalizedTurn, ...]:
        return tuple(t for t in self.turns if t.speaker_role == SpeakerRole.AGENT)

    def customer_turns(self) -> Tuple[NormalizedTurn, ...]:
        return tuple(t for t in self.turns if t.speaker_role == SpeakerRole.CUSTOMER)

    def all_canonical_tokens(self) -> Tuple[CanonicalToken, ...]:
        return tuple(tok for t in self.turns for tok in t.canonical_tokens)

    def customer_canonical_tokens(self) -> Tuple[CanonicalToken, ...]:
        return tuple(tok for t in self.customer_turns() for tok in t.canonical_tokens)

    def agent_canonical_tokens(self) -> Tuple[CanonicalToken, ...]:
        return tuple(tok for t in self.agent_turns() for tok in t.canonical_tokens)

    # -- summary ----------------------------------------------------------

    def category_summary(self) -> Dict[str, int]:
        c: Counter = Counter()
        for t in self.turns:
            c.update(t.canonical_category_counts())
        return dict(c)

    def customer_category_summary(self) -> Dict[str, int]:
        c: Counter = Counter()
        for t in self.customer_turns():
            c.update(t.canonical_category_counts())
        return dict(c)

    def agent_category_summary(self) -> Dict[str, int]:
        c: Counter = Counter()
        for t in self.agent_turns():
            c.update(t.canonical_category_counts())
        return dict(c)

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict:
        return _to_jsonable(self)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def normalize_parsed(parsed: ParsedTranscript) -> NormalizedTranscript:
    """Run the full preprocessing pipeline over an already-parsed transcript."""
    role_assignments = infer_speaker_roles(parsed.turns)
    turns_out: List[NormalizedTurn] = [
        _normalise_turn(turn, role_assignments) for turn in parsed.turns
    ]
    return NormalizedTranscript(
        source_file=parsed.source_file,
        metadata=parsed.metadata,
        role_assignments=role_assignments,
        turns=tuple(turns_out),
    )


def normalize_text(text: str, source_file: str = "") -> NormalizedTranscript:
    """Parse a transcript string and run the pipeline over it."""
    parsed = parse_transcript_text(text, source_file=source_file)
    return normalize_parsed(parsed)


def normalize_file(path: str) -> NormalizedTranscript:
    """Parse a transcript file path and run the pipeline over it."""
    parsed = parse_transcript_file(path)
    return normalize_parsed(parsed)


def _normalise_turn(
    turn: ParsedTurn, roles: Dict[str, RoleAssignment]
) -> NormalizedTurn:
    """Apply boilerplate stripping and canonicalisation to a single turn."""
    role_assn = roles.get(turn.speaker_label)
    role = role_assn.role if role_assn else SpeakerRole.UNKNOWN
    role_conf = role_assn.confidence if role_assn else 0.0

    cleaned_text, removed_spans = strip_boilerplate(turn.text)

    # Canonicalise on cleaned text, then re-project offsets to raw_text.
    cleaned_tokens = canonicalize(cleaned_text)
    raw_tokens = _project_tokens_back_to_raw(cleaned_tokens, turn.text, removed_spans)

    return NormalizedTurn(
        turn_index=turn.turn_index,
        speaker_label=turn.speaker_label,
        speaker_role=role,
        speaker_role_confidence=role_conf,
        start_time=turn.start_time,
        end_time=turn.end_time,
        asr_confidence=turn.asr_confidence,
        raw_text=turn.text,
        cleaned_text=cleaned_text,
        canonical_tokens=tuple(raw_tokens),
        removed_spans=tuple(removed_spans),
    )


def _project_tokens_back_to_raw(
    tokens: List[CanonicalToken],
    raw_text: str,
    removed_spans: List[RemovedSpan],
) -> List[CanonicalToken]:
    """Translate token offsets from cleaned-text space back to raw-text space.

    Surface strings are short multi-word phrases that are essentially
    unique within a turn; a cursor-advancing find() is reliable in
    practice. Tokens whose surface cannot be located keep their
    cleaned-text offsets (they remain debuggable through ``surface``
    and ``canonical`` even if offsets are approximate).
    """
    if not tokens or not removed_spans:
        return list(tokens)

    projected: List[CanonicalToken] = []
    cursor_raw = 0
    for tok in tokens:
        idx = raw_text.find(tok.surface, cursor_raw)
        if idx == -1:
            idx = raw_text.find(tok.surface)
        if idx == -1:
            projected.append(tok)
            continue
        new_start = idx
        new_end = idx + len(tok.surface)
        cursor_raw = new_end
        projected.append(
            CanonicalToken(
                canonical=tok.canonical,
                category=tok.category,
                surface=tok.surface,
                start=new_start,
                end=new_end,
                entry=tok.entry,
            )
        )
    return projected


# ---------------------------------------------------------------------------
# JSON-serialisation helpers
# ---------------------------------------------------------------------------


def _to_jsonable(obj: NormalizedTranscript) -> dict:
    return {
        "source_file": obj.source_file,
        "metadata": _meta_to_dict(obj.metadata),
        "role_assignments": {
            lbl: _role_to_dict(r) for lbl, r in obj.role_assignments.items()
        },
        "turns": [_turn_to_dict(t) for t in obj.turns],
        "summary": {
            "num_turns": len(obj.turns),
            "category_summary": obj.category_summary(),
            "customer_category_summary": obj.customer_category_summary(),
            "agent_category_summary": obj.agent_category_summary(),
        },
    }


def _meta_to_dict(m: TranscriptMetadata) -> dict:
    return {
        "account": m.account,
        "call": m.call,
        "file": m.file,
        "transcript_id": m.transcript_id,
        "language": m.language,
        "duration": m.duration,
        "asr_confidence": m.asr_confidence,
    }


def _role_to_dict(r: RoleAssignment) -> dict:
    return {
        "role": r.role.value,
        "confidence": round(r.confidence, 4),
        "agent_hits": r.agent_hits,
        "total_turns": r.total_turns,
        "evidence": [
            {"turn_index": h.turn_index, "anchor": h.anchor, "start": h.start, "end": h.end}
            for h in r.evidence
        ],
    }


def _turn_to_dict(t: NormalizedTurn) -> dict:
    return {
        "turn_index": t.turn_index,
        "speaker_label": t.speaker_label,
        "speaker_role": t.speaker_role.value,
        "speaker_role_confidence": round(t.speaker_role_confidence, 4),
        "start_time": t.start_time,
        "end_time": t.end_time,
        "asr_confidence": t.asr_confidence,
        "raw_text": t.raw_text,
        "cleaned_text": t.cleaned_text,
        "canonical_tokens": [
            {
                "canonical": tok.canonical,
                "category": tok.category,
                "surface": tok.surface,
                "start": tok.start,
                "end": tok.end,
            }
            for tok in t.canonical_tokens
        ],
        "removed_spans": [
            {
                "start": s.start,
                "end": s.end,
                "reason": s.reason,
                "anchor": s.anchor,
                "text": s.text,
            }
            for s in t.removed_spans
        ],
    }


def to_json(normalized: NormalizedTranscript, *, indent: int = 2) -> str:
    """Serialise a NormalizedTranscript to a JSON string."""
    return json.dumps(normalized.to_dict(), indent=indent, ensure_ascii=False)
