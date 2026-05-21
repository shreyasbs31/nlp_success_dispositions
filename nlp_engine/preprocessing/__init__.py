"""Preprocessing layer — Raw transcript → NormalizedTranscript.

Responsibilities:
  * Parse the Deepgram .txt format into ``ParsedTranscript`` objects.
  * Infer agent / customer speaker roles from anchor phrases.
  * Detect and strip boilerplate (disclaimers, recording notices, etc.).
  * Canonicalise surface forms into a small set of canonical tokens
    that downstream layers can reason over.
  * Bundle the result into an immutable ``NormalizedTranscript``.

The public entry points re-exported here cover ~95% of legitimate
external uses. Reach into the individual modules only when you need
lower-level building blocks (e.g. running the canonicaliser on a
plain string for debugging).
"""

from __future__ import annotations

from .boilerplate import RemovedSpan, strip_boilerplate
from .canonicalize import CanonicalToken, canonicalize
from .keyword_bank import AGENT_ANCHORS, LEXICON, KeywordEntry
from .normalize import (
    NormalizedTranscript,
    NormalizedTurn,
    normalize_file,
    normalize_parsed,
    normalize_text,
)
from .speaker_role import SpeakerRole, infer_speaker_roles
from .transcript_io import ParsedTranscript, ParsedTurn, parse_transcript_file, parse_transcript_text

__all__ = [
    "AGENT_ANCHORS",
    "CanonicalToken",
    "KeywordEntry",
    "LEXICON",
    "NormalizedTranscript",
    "NormalizedTurn",
    "ParsedTranscript",
    "ParsedTurn",
    "RemovedSpan",
    "SpeakerRole",
    "canonicalize",
    "infer_speaker_roles",
    "normalize_file",
    "normalize_parsed",
    "normalize_text",
    "parse_transcript_file",
    "parse_transcript_text",
    "strip_boilerplate",
]
