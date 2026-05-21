"""canonicalize — longest-match phrase-to-canonical-token mapping.

Algorithm
---------
1. Build a single flat list of (lowercased variant, KeywordEntry) pairs
   sourced from ``keyword_bank.LEXICON``.
2. Sort that list by descending variant length so that multi-word
   phrases are tried before their constituent words. "kar diya" must
   beat "kar"; "auto debit" must beat "auto".
3. Scan the input left-to-right. At each position, try every variant
   in length order. The first match whose boundaries are valid is
   accepted, the matched range is reserved, and the cursor jumps to
   the end of the match.

Word-boundary handling
----------------------
Tokens may be Devanagari, ASCII letters, ASCII digits, or a mix. A
match is accepted only when:
  - the character immediately BEFORE the match is non-word (or start
    of string), AND
  - the character immediately AFTER the match is non-word (or end
    of string).

"Word" means: ASCII alphanumeric OR Devanagari (U+0900–U+097F).

Whitespace handling
-------------------
Before matching we collapse runs of whitespace to a single space.
Variants in ``LEXICON`` are stored in their canonical single-space form,
so this collapse aligns the input with the lexicon without losing offsets
(we maintain an offset map back to the original string).

Output
------
A list of ``CanonicalToken`` objects. Each token carries:
  - the canonical name (e.g., ``DO.PAST.PERFECTIVE``)
  - the category (e.g., ``VERB.PAYMENT.PAST``)
  - the surface form that was matched
  - char-offset span into the ORIGINAL input text
  - the source ``KeywordEntry`` (for debug / evidence trail)

The same text may also be useful as a "canonicalised view" where matched
spans are replaced by their canonical name in square brackets — see
``render_canonical_view``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .keyword_bank import KeywordEntry, LEXICON


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalToken:
    canonical: str
    category: str
    surface: str
    start: int  # offset into the ORIGINAL input string
    end: int  # offset into the ORIGINAL input string
    entry: KeywordEntry  # full keyword bank entry for debug


# ---------------------------------------------------------------------------
# Boundary helpers
# ---------------------------------------------------------------------------


def _is_word_char(ch: str) -> bool:
    """True for ASCII alphanumeric OR Devanagari (U+0900–U+097F)."""
    if not ch:
        return False
    if ch.isalnum():
        return True
    code = ord(ch)
    return 0x0900 <= code <= 0x097F


def _has_word_boundary(text: str, start: int, end: int) -> bool:
    """True if positions ``start`` and ``end`` are at word boundaries."""
    left_ok = start == 0 or not _is_word_char(text[start - 1])
    right_ok = end == len(text) or not _is_word_char(text[end])
    return left_ok and right_ok


# ---------------------------------------------------------------------------
# Lexicon index (built once at import time)
# ---------------------------------------------------------------------------


def _normalise_phrase(s: str) -> str:
    """Lowercase + collapse internal whitespace runs to a single space."""
    return re.sub(r"\s+", " ", s.lower()).strip()


@dataclass(frozen=True)
class _IndexedVariant:
    variant_lc: str  # lowercased, single-space-normalised
    entry: KeywordEntry


def _build_index() -> Tuple[_IndexedVariant, ...]:
    seen_pairs: set[Tuple[str, str]] = set()
    out: List[_IndexedVariant] = []
    for entry in LEXICON:
        for variant in entry.variants:
            v_lc = _normalise_phrase(variant)
            if not v_lc:
                continue
            key = (v_lc, entry.canonical)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            out.append(_IndexedVariant(variant_lc=v_lc, entry=entry))
    # Sort by descending variant length so longest match is tried first.
    out.sort(key=lambda v: len(v.variant_lc), reverse=True)
    return tuple(out)


def _build_first_char_index(
    variants: Tuple[_IndexedVariant, ...],
) -> Dict[str, Tuple[_IndexedVariant, ...]]:
    """Group variants by their first character (lowercased).

    At scan time we only need to try variants whose first character
    matches the current position, which is a ~10-30x speedup on real
    transcripts vs. iterating the whole length-sorted list per position.
    Each per-character bucket is already in descending-length order
    (because we iterate ``variants`` which is sorted).
    """
    buckets: Dict[str, List[_IndexedVariant]] = defaultdict(list)
    for v in variants:
        buckets[v.variant_lc[0]].append(v)
    return {k: tuple(vs) for k, vs in buckets.items()}


# The index is immutable and built once when the module is imported.
_VARIANT_INDEX: Tuple[_IndexedVariant, ...] = _build_index()
_FIRST_CHAR_INDEX: Dict[str, Tuple[_IndexedVariant, ...]] = _build_first_char_index(
    _VARIANT_INDEX
)


# ---------------------------------------------------------------------------
# Whitespace-collapse with offset map
# ---------------------------------------------------------------------------


def _collapse_whitespace_with_map(text: str) -> Tuple[str, List[int]]:
    """Return (collapsed_text, offset_map).

    ``offset_map[i]`` is the offset in the original ``text`` of
    character ``collapsed_text[i]``. A trailing entry equal to
    ``len(text)`` is appended so callers can use the map for both
    start and end positions.
    """
    out_chars: List[str] = []
    offset_map: List[int] = []
    prev_was_space = False
    leading = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if leading:
                continue
            if prev_was_space:
                continue
            out_chars.append(" ")
            offset_map.append(i)
            prev_was_space = True
        else:
            out_chars.append(ch)
            offset_map.append(i)
            prev_was_space = False
            leading = False
    # Strip a trailing space if present.
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        offset_map.pop()
    offset_map.append(len(text))
    return "".join(out_chars), offset_map


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------


def canonicalize(text: str) -> List[CanonicalToken]:
    """Return canonical tokens found in ``text``.

    Tokens are emitted in order of start offset (in the original text).
    Matches do not overlap.
    """
    if not text:
        return []

    collapsed, offset_map = _collapse_whitespace_with_map(text)
    collapsed_lc = collapsed.lower()

    consumed = [False] * len(collapsed)
    tokens: List[CanonicalToken] = []

    pos = 0
    while pos < len(collapsed_lc):
        if consumed[pos] or collapsed_lc[pos].isspace():
            pos += 1
            continue
        matched: Optional[_IndexedVariant] = None
        match_len = 0
        candidates = _FIRST_CHAR_INDEX.get(collapsed_lc[pos])
        if candidates is not None:
            for variant in candidates:
                v = variant.variant_lc
                end = pos + len(v)
                if end > len(collapsed_lc):
                    continue
                if collapsed_lc[pos:end] != v:
                    continue
                if not _has_word_boundary(collapsed_lc, pos, end):
                    continue
                # Check no consumed positions in the proposed range.
                if any(consumed[i] for i in range(pos, end)):
                    continue
                matched = variant
                match_len = len(v)
                break

        if matched is None:
            pos += 1
            continue

        # Map collapsed offsets back to original offsets.
        orig_start = offset_map[pos]
        orig_end = offset_map[pos + match_len]
        surface = text[orig_start:orig_end]

        tokens.append(
            CanonicalToken(
                canonical=matched.entry.canonical,
                category=matched.entry.category,
                surface=surface,
                start=orig_start,
                end=orig_end,
                entry=matched.entry,
            )
        )
        for i in range(pos, pos + match_len):
            consumed[i] = True
        pos += match_len

    tokens.sort(key=lambda t: t.start)
    return tokens


def render_canonical_view(text: str, tokens: Optional[List[CanonicalToken]] = None) -> str:
    """Return a debug-friendly view of ``text`` with matched spans
    replaced by ``[CANONICAL_NAME]``. Useful for eyeballing how the
    canonicaliser is interpreting a turn.
    """
    if tokens is None:
        tokens = canonicalize(text)
    if not tokens:
        return text
    out: List[str] = []
    cursor = 0
    for tok in tokens:
        out.append(text[cursor : tok.start])
        out.append(f"[{tok.canonical}]")
        cursor = tok.end
    out.append(text[cursor:])
    return "".join(out)


def tokens_by_category(
    tokens: List[CanonicalToken], category_prefix: str
) -> List[CanonicalToken]:
    """Helper: return tokens whose category starts with ``category_prefix``."""
    return [t for t in tokens if t.category.startswith(category_prefix)]
