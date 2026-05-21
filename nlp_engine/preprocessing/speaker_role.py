"""speaker_role — infer AGENT vs CUSTOMER for each Speaker label.

Phase 1 finding §1.1: in the Deepgram exports, the mapping
``Speaker A`` / ``Speaker B`` -> role is **inconsistent across files**.
We cannot trust the label ordering. Role must be inferred from content.

Approach
--------
1. Each turn is scanned for occurrences of AGENT_ANCHORS — high-precision
   insurance-jargon phrases (employee ID, recording disclaimer, company
   intro, survey pitch, contact-info dump, app promo).
2. Per speaker label we accumulate the number of AGENT anchor hits.
3. The label with the highest hit count becomes ``AGENT``. The other
   label(s) become ``CUSTOMER``. Ties or zero-hit calls become ``UNKNOWN``.
4. We never assign two AGENT roles to one call — if two labels tie, the
   tie-breaker is "earlier-appearing label wins" (agents almost always
   open the call).

This is intentionally simpler than scoring every utterance independently:
in a 2-party renewal call the agent identity is stable across turns,
and aggregating evidence is more robust than per-utterance heuristics.

Output
------
``RoleAssignment`` per speaker label with role, confidence, and the list
of anchor strings that fired (so the decision is fully debuggable).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Tuple

from .keyword_bank import AGENT_ANCHORS
from .transcript_io import ParsedTurn


class SpeakerRole(str, Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class AnchorHit:
    """One occurrence of an AGENT_ANCHOR inside a turn."""

    turn_index: int
    anchor: str
    start: int
    end: int


@dataclass(frozen=True)
class RoleAssignment:
    """Result of role inference for a single speaker label."""

    speaker_label: str
    role: SpeakerRole
    confidence: float
    agent_hits: int
    total_turns: int
    evidence: Tuple[AnchorHit, ...] = field(default_factory=tuple)


# Pre-lowercased anchor list for case-insensitive scanning. We keep the
# original casing for the evidence record so debug output looks natural.
_AGENT_ANCHORS_LC: Tuple[Tuple[str, str], ...] = tuple(
    (a.lower(), a) for a in AGENT_ANCHORS
)


def _find_anchor_hits(turn: ParsedTurn) -> List[AnchorHit]:
    """Locate every AGENT_ANCHOR occurrence inside a turn's text.

    Matching is case-insensitive substring matching. Devanagari is
    case-invariant so this is safe. We do not require word boundaries
    for anchor matching because these phrases are already 2+ tokens
    and accidental sub-string overlap is vanishingly unlikely.
    """
    hits: List[AnchorHit] = []
    haystack = turn.text.lower()
    for needle_lc, original in _AGENT_ANCHORS_LC:
        start = 0
        while True:
            idx = haystack.find(needle_lc, start)
            if idx == -1:
                break
            hits.append(
                AnchorHit(
                    turn_index=turn.turn_index,
                    anchor=original,
                    start=idx,
                    end=idx + len(needle_lc),
                )
            )
            start = idx + len(needle_lc)
    return hits


def infer_speaker_roles(turns: Iterable[ParsedTurn]) -> Dict[str, RoleAssignment]:
    """Infer the role of each speaker label across a transcript.

    Returns a dict keyed by the speaker_label string (e.g., ``"Speaker A"``).
    """
    turns = list(turns)

    # Accumulate anchor hits per speaker label, preserving first-seen order.
    speaker_order: List[str] = []
    hits_by_label: Dict[str, List[AnchorHit]] = defaultdict(list)
    turn_count_by_label: Dict[str, int] = defaultdict(int)

    for turn in turns:
        if turn.speaker_label not in speaker_order:
            speaker_order.append(turn.speaker_label)
        turn_count_by_label[turn.speaker_label] += 1
        hits_by_label[turn.speaker_label].extend(_find_anchor_hits(turn))

    assignments: Dict[str, RoleAssignment] = {}

    if not speaker_order:
        return assignments

    # Determine which label is AGENT: highest anchor count; tie -> first speaker.
    hit_counts = {lbl: len(hits_by_label[lbl]) for lbl in speaker_order}
    max_hits = max(hit_counts.values())

    if max_hits == 0:
        # No agent jargon anywhere -> we cannot tell.
        for lbl in speaker_order:
            assignments[lbl] = RoleAssignment(
                speaker_label=lbl,
                role=SpeakerRole.UNKNOWN,
                confidence=0.0,
                agent_hits=0,
                total_turns=turn_count_by_label[lbl],
                evidence=(),
            )
        return assignments

    # First label in turn-order among the maxima -> AGENT.
    agent_label: str = next(lbl for lbl in speaker_order if hit_counts[lbl] == max_hits)

    total_hits = sum(hit_counts.values())
    for lbl in speaker_order:
        if lbl == agent_label:
            # Confidence: share of agent-anchor hits this speaker holds.
            conf = hit_counts[lbl] / total_hits if total_hits else 0.0
            assignments[lbl] = RoleAssignment(
                speaker_label=lbl,
                role=SpeakerRole.AGENT,
                confidence=conf,
                agent_hits=hit_counts[lbl],
                total_turns=turn_count_by_label[lbl],
                evidence=tuple(hits_by_label[lbl]),
            )
        else:
            # Non-agent speakers default to CUSTOMER. Confidence is the
            # *agent* speaker's confidence — i.e. we are sure THIS isn't
            # the agent to the same degree we're sure the OTHER one is.
            conf = hit_counts[agent_label] / total_hits if total_hits else 0.0
            assignments[lbl] = RoleAssignment(
                speaker_label=lbl,
                role=SpeakerRole.CUSTOMER,
                confidence=conf,
                agent_hits=hit_counts[lbl],
                total_turns=turn_count_by_label[lbl],
                evidence=tuple(hits_by_label[lbl]),
            )
    return assignments


def role_for_label(
    assignments: Dict[str, RoleAssignment], label: str
) -> SpeakerRole:
    """Convenience accessor; returns UNKNOWN if label is missing."""
    assignment = assignments.get(label)
    if assignment is None:
        return SpeakerRole.UNKNOWN
    return assignment.role
