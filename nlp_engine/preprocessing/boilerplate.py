"""boilerplate — strip non-semantic spans from a turn.

The transcripts are littered with agent-side boilerplate that injects
fake channel/instrument mentions if treated as semantic content:

  * recording / training / quality disclaimer
  * employee ID read-out
  * policy number read-out
  * survey-pitch (0 to 10 scale)
  * contact-info dump (toll-free, WhatsApp)
  * app-store promo
  * closing thank-you

If we feed these spans into the canonicaliser, agent disclaimers
contribute spurious CHANNEL.ONLINE_LINK / CHANNEL.ONLINE_APP /
INSTRUMENT.LINK_GATEWAY tokens that have nothing to do with the
customer's behaviour.

Approach
--------
**Anchor + extend, never freeform regex.** Each anchor is a
high-precision phrase (e.g. "internal training"). When found, we
extend the removed span:

  * to the end of the current sentence (next `.` `?` `!` `।` or newline),
    OR
  * to the end of the turn if the anchor is the kind that runs to
    closing (survey pitch, contact-info dump, app promo, closing
    thank-you).

The choice is data-driven from the anchor's ``extend_to_end_of_turn``
flag in ``keyword_bank.BOILERPLATE_ANCHORS``.

In addition we strip identifier sequences (policy numbers, employee
IDs, phone numbers) using ``IDENTIFIER_ANCHORS`` with a max-char
window — safer than greedy digit-word regex because we never falsely
eat "2 दिन में" or "11 बजे" which are legitimate semantic content.

Output
------
``RemovedSpan`` objects with ``start``/``end`` offsets into the
original turn text, plus a ``reason`` tag for explainability.
The caller can produce a cleaned-text view by removing those spans.

Identifier spans never accidentally remove customer commitments
because:
  - identifier anchors only fire after explicit agent-jargon anchors
    (policy number, employee ID, toll-free number, etc.);
  - the max-window is short (80-180 characters), well below the
    typical length of a customer commitment statement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .keyword_bank import (
    BOILERPLATE_ANCHORS,
    IDENTIFIER_ANCHORS,
    BoilerplateAnchor,
    IdentifierAnchor,
)


# Sentence terminators we recognise: ASCII punctuation, Devanagari danda,
# Devanagari double danda, and newline.
_SENTENCE_END_CHARS = ".!?।॥\n"


@dataclass(frozen=True)
class RemovedSpan:
    """A span marked as boilerplate, to be removed from the cleaned text.

    Offsets are into the *original* turn text.
    """

    start: int
    end: int
    text: str
    reason: str
    anchor: str


# ---------------------------------------------------------------------------
# Sentence boundary helpers
# ---------------------------------------------------------------------------


def _find_sentence_end(text: str, start: int) -> int:
    """Return the index AFTER the next sentence terminator at or after
    ``start``. If none, returns ``len(text)``."""
    for i in range(start, len(text)):
        if text[i] in _SENTENCE_END_CHARS:
            return i + 1
    return len(text)


def _find_sentence_start(text: str, before: int) -> int:
    """Return the index of the first non-space char of the sentence
    that contains position ``before``. Used to extend a span leftward
    so we don't leave stray fragments like "बता 2 सर मेरी" before the
    employee-ID anchor."""
    if before <= 0:
        return 0
    i = before - 1
    while i >= 0 and text[i] not in _SENTENCE_END_CHARS:
        i -= 1
    return i + 1


# ---------------------------------------------------------------------------
# Anchor detection
# ---------------------------------------------------------------------------


def _detect_boilerplate_anchors(text: str) -> List[RemovedSpan]:
    """Find every BOILERPLATE_ANCHOR occurrence in ``text``."""
    spans: List[RemovedSpan] = []
    haystack = text.lower()
    for anchor in BOILERPLATE_ANCHORS:
        needle = anchor.anchor.lower()
        search_from = 0
        while True:
            idx = haystack.find(needle, search_from)
            if idx == -1:
                break
            if anchor.extend_to_end_of_turn:
                # For end-of-turn anchors (survey pitch, contact info,
                # closing) we anchor the start AT the anchor itself,
                # never reaching back into earlier content. Otherwise
                # legitimate openers like "thik hai sir" get devoured.
                span_start = idx
                end = len(text)
            else:
                # For inline disclaimers we extend to the surrounding
                # sentence so we don't leave dangling fragments.
                span_start = _find_sentence_start(text, idx)
                end = _find_sentence_end(text, idx + len(needle))
            spans.append(
                RemovedSpan(
                    start=span_start,
                    end=end,
                    text=text[span_start:end],
                    reason=anchor.reason,
                    anchor=anchor.anchor,
                )
            )
            search_from = idx + len(needle)
    return spans


def _detect_identifier_anchors(text: str) -> List[RemovedSpan]:
    """Find IDENTIFIER_ANCHOR occurrences and capture the following identifier sequence."""
    spans: List[RemovedSpan] = []
    haystack = text.lower()
    for anchor in IDENTIFIER_ANCHORS:
        needle = anchor.anchor.lower()
        search_from = 0
        while True:
            idx = haystack.find(needle, search_from)
            if idx == -1:
                break
            anchor_end = idx + len(needle)
            window_end = min(len(text), anchor_end + anchor.max_chars_after_anchor)
            sentence_end = _find_sentence_end(text, anchor_end)
            end = min(window_end, sentence_end)
            spans.append(
                RemovedSpan(
                    start=idx,
                    end=end,
                    text=text[idx:end],
                    reason=anchor.reason,
                    anchor=anchor.anchor,
                )
            )
            search_from = end
    return spans


# ---------------------------------------------------------------------------
# Span merging
# ---------------------------------------------------------------------------


def _merge_overlapping(spans: List[RemovedSpan]) -> List[RemovedSpan]:
    """Merge overlapping or adjacent spans into single contiguous spans.

    When merging, we concatenate distinct reason tags so we can still
    explain why the merged span was removed. ``anchor`` field of the
    merged span carries the first anchor that fired.
    """
    if not spans:
        return []
    spans_sorted = sorted(spans, key=lambda s: (s.start, s.end))
    merged: List[RemovedSpan] = [spans_sorted[0]]
    for nxt in spans_sorted[1:]:
        last = merged[-1]
        if nxt.start <= last.end:
            new_end = max(last.end, nxt.end)
            reasons = last.reason.split("+")
            if nxt.reason not in reasons:
                reasons.append(nxt.reason)
            merged[-1] = RemovedSpan(
                start=last.start,
                end=new_end,
                text="",  # filled in below
                reason="+".join(reasons),
                anchor=last.anchor,
            )
        else:
            merged.append(nxt)
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_boilerplate(text: str) -> List[RemovedSpan]:
    """Return the (merged) list of boilerplate spans in ``text``.

    Each span carries offsets into ``text`` and a ``reason`` tag.
    The list is sorted by start offset and contains no overlaps.
    """
    if not text:
        return []
    raw_spans = _detect_boilerplate_anchors(text) + _detect_identifier_anchors(text)
    merged = _merge_overlapping(raw_spans)
    # Re-materialise the .text slices on the merged spans so they reflect
    # the actual contiguous string that will be removed.
    return [
        RemovedSpan(
            start=s.start,
            end=s.end,
            text=text[s.start : s.end],
            reason=s.reason,
            anchor=s.anchor,
        )
        for s in merged
    ]


def strip_boilerplate(text: str) -> Tuple[str, List[RemovedSpan]]:
    """Return ``(cleaned_text, removed_spans)``.

    ``cleaned_text`` has all detected boilerplate excised. A single space
    is inserted in place of each removed span to prevent accidental word
    fusion across the gap.
    """
    spans = detect_boilerplate(text)
    if not spans:
        return text, []
    out_parts: List[str] = []
    cursor = 0
    for span in spans:
        out_parts.append(text[cursor : span.start])
        out_parts.append(" ")
        cursor = span.end
    out_parts.append(text[cursor:])
    cleaned = "".join(out_parts)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, spans
