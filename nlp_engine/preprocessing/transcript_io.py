"""transcript_io — Deepgram .txt transcript parser.

The Deepgram export format we work with:

    ======================================================================
    Account: ...
    Call: ...
    File: ...
    Transcript ID: <uuid>
    Language: hi
    Duration: 7m 0s
    Confidence: 0.9180414
    ======================================================================

    --- Speaker Transcript ---

    [00:19.000 --> 00:51.460] Speaker A conf=0.93:
      hello good afternoon ...

    [00:51.540 --> 00:54.380] Speaker B conf=0.93:
      मेरा पॉलिसी नंबर क्या ...

    --- Detected Entities ---

      [00:22.200] person_name          -> suresh

    --- Topic Categories (IAB) ---

      PersonalFinance>Insurance>LifeInsurance        1.000

This module is purely I/O and contains no semantic logic. Downstream
modules consume the structured ``ParsedTranscript`` it returns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptMetadata:
    account: Optional[str] = None
    call: Optional[str] = None
    file: Optional[str] = None
    transcript_id: Optional[str] = None
    language: Optional[str] = None
    duration: Optional[str] = None
    asr_confidence: Optional[float] = None


@dataclass(frozen=True)
class ParsedTurn:
    """A single speaker turn from the Deepgram transcript.

    ``text`` is whitespace-normalised (no leading/trailing spaces, no
    repeated whitespace). The raw multi-line form is preserved in
    ``raw_text`` for debugging.
    """

    turn_index: int
    speaker_label: str
    start_time: float
    end_time: float
    asr_confidence: float
    text: str
    raw_text: str


@dataclass(frozen=True)
class DetectedEntity:
    timestamp: float
    entity_type: str
    value: str


@dataclass(frozen=True)
class ParsedTranscript:
    source_file: str
    metadata: TranscriptMetadata
    turns: Tuple[ParsedTurn, ...]
    detected_entities: Tuple[DetectedEntity, ...]
    iab_categories: Tuple[Tuple[str, float], ...]

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def speaker_labels(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for t in self.turns:
            if t.speaker_label not in seen:
                seen.append(t.speaker_label)
        return tuple(seen)


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

_SECTION_SPEAKER = "--- Speaker Transcript ---"
_SECTION_ENTITIES = "--- Detected Entities ---"
_SECTION_IAB = "--- Topic Categories (IAB) ---"

# Turn header e.g. "[00:19.000 --> 00:51.460] Speaker A conf=0.93:"
_TURN_HEADER_RE = re.compile(
    r"^\["
    r"(?P<start>\d{2,}:\d{2}\.\d{1,3})"
    r"\s*-->\s*"
    r"(?P<end>\d{2,}:\d{2}\.\d{1,3})"
    r"\]\s+"
    r"(?P<speaker>Speaker\s+\S+)"
    r"\s+conf=(?P<conf>\d+\.\d+)\s*:\s*$"
)

# Entity line e.g. "  [00:22.200] person_name          -> suresh"
_ENTITY_RE = re.compile(
    r"^\s*\[(?P<ts>\d{2,}:\d{2}\.\d{1,3})\]\s+"
    r"(?P<type>\S+)\s*->\s*(?P<value>.+?)\s*$"
)

# IAB line e.g. "  PersonalFinance>Insurance>LifeInsurance        1.000"
_IAB_RE = re.compile(r"^\s*(?P<category>\S+)\s+(?P<score>\d+\.\d+)\s*$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_seconds(timestamp: str) -> float:
    """Convert 'MM:SS.sss' (or 'HH:MM:SS.sss') into seconds."""
    parts = timestamp.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"unrecognised timestamp format: {timestamp!r}")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def parse_transcript_file(path: str) -> ParsedTranscript:
    """Parse a Deepgram .txt transcript export."""
    with open(path, "r", encoding="utf-8") as fp:
        text = fp.read()
    return parse_transcript_text(text, source_file=path)


def parse_transcript_text(text: str, source_file: str = "") -> ParsedTranscript:
    """Parse a Deepgram .txt transcript already loaded into a string."""
    metadata = _parse_metadata(text)
    turns = _parse_turns(text)
    entities = _parse_entities(text)
    iab = _parse_iab(text)

    return ParsedTranscript(
        source_file=source_file,
        metadata=metadata,
        turns=tuple(turns),
        detected_entities=tuple(entities),
        iab_categories=tuple(iab),
    )


def _parse_metadata(text: str) -> TranscriptMetadata:
    md = {
        "account": None,
        "call": None,
        "file": None,
        "transcript_id": None,
        "language": None,
        "duration": None,
        "asr_confidence": None,
    }

    in_header = False
    fence_count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("====="):
            fence_count += 1
            if fence_count == 1:
                in_header = True
                continue
            in_header = False
            break
        if not in_header:
            continue
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key = key.strip().lower()
        value = value.strip()
        if key == "account":
            md["account"] = value
        elif key == "call":
            md["call"] = value
        elif key == "file":
            md["file"] = value
        elif key == "transcript id":
            md["transcript_id"] = value
        elif key == "language":
            md["language"] = value
        elif key == "duration":
            md["duration"] = value
        elif key == "confidence":
            try:
                md["asr_confidence"] = float(value)
            except ValueError:
                md["asr_confidence"] = None

    return TranscriptMetadata(**md)


def _slice_section(text: str, start_marker: str, end_markers: Tuple[str, ...]) -> str:
    """Return the substring of ``text`` between ``start_marker`` and the
    first occurrence of any marker in ``end_markers``."""
    start = text.find(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    end = len(text)
    for marker in end_markers:
        idx = text.find(marker, start)
        if idx != -1 and idx < end:
            end = idx
    return text[start:end]


def _parse_turns(text: str) -> List[ParsedTurn]:
    section = _slice_section(
        text,
        _SECTION_SPEAKER,
        end_markers=(_SECTION_ENTITIES, _SECTION_IAB),
    )
    if not section:
        return []

    turns: List[ParsedTurn] = []
    current_header: Optional[re.Match] = None
    current_lines: List[str] = []
    current_raw: List[str] = []

    def flush() -> None:
        if current_header is None:
            return
        idx = len(turns)
        joined_text = " ".join(line.strip() for line in current_lines if line.strip())
        joined_text = re.sub(r"\s+", " ", joined_text).strip()
        raw = "\n".join(current_raw)
        turns.append(
            ParsedTurn(
                turn_index=idx,
                speaker_label=current_header.group("speaker").strip(),
                start_time=_to_seconds(current_header.group("start")),
                end_time=_to_seconds(current_header.group("end")),
                asr_confidence=float(current_header.group("conf")),
                text=joined_text,
                raw_text=raw,
            )
        )

    for raw_line in section.splitlines():
        m = _TURN_HEADER_RE.match(raw_line.strip())
        if m is not None:
            flush()
            current_header = m
            current_lines = []
            current_raw = [raw_line]
            continue
        if current_header is None:
            continue
        current_raw.append(raw_line)
        current_lines.append(raw_line)

    flush()
    return turns


def _parse_entities(text: str) -> List[DetectedEntity]:
    section = _slice_section(text, _SECTION_ENTITIES, end_markers=(_SECTION_IAB,))
    if not section:
        return []

    entities: List[DetectedEntity] = []
    for line in section.splitlines():
        m = _ENTITY_RE.match(line)
        if m is None:
            continue
        entities.append(
            DetectedEntity(
                timestamp=_to_seconds(m.group("ts")),
                entity_type=m.group("type"),
                value=m.group("value").strip(),
            )
        )
    return entities


def _parse_iab(text: str) -> List[Tuple[str, float]]:
    section = _slice_section(text, _SECTION_IAB, end_markers=("\n\n\n",))
    if not section:
        return []
    out: List[Tuple[str, float]] = []
    for line in section.splitlines():
        m = _IAB_RE.match(line)
        if m is None:
            continue
        try:
            score = float(m.group("score"))
        except ValueError:
            continue
        out.append((m.group("category"), score))
    return out
