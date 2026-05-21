"""event_utils — helpers for Phase 3 extraction.

Functions here are pure: they take canonical tokens / turns and return
selections of them, without producing events directly. The rule layer
in ``event_extractor.py`` composes these helpers.

Why factor them out
-------------------
The same proximity / aggregation patterns appear in many rules:
"channel canonicals in the same turn", "the closest time anchor to a
given verb", "is this customer turn responding to an agent prompt?".
A single tested implementation prevents the rule layer from
re-inventing them with subtle bugs.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..preprocessing.canonicalize import CanonicalToken
from .event_models import (
    BANK_NAME_CANONICALS,
    KNOWN_CHANNELS,
    Aspect,
    EventEvidence,
    Strength,
    TimeAnchor,
)
from ..preprocessing.normalize import NormalizedTurn
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Token-by-category selectors
# ---------------------------------------------------------------------------


def tokens_with_canonicals(
    tokens: Sequence[CanonicalToken], names: Sequence[str]
) -> List[CanonicalToken]:
    name_set = set(names)
    return [t for t in tokens if t.canonical in name_set]


def tokens_with_category(
    tokens: Sequence[CanonicalToken], category_prefix: str
) -> List[CanonicalToken]:
    return [t for t in tokens if t.category.startswith(category_prefix)]


def first_token_with_category(
    tokens: Sequence[CanonicalToken], category_prefix: str
) -> Optional[CanonicalToken]:
    for t in tokens:
        if t.category.startswith(category_prefix):
            return t
    return None


# ---------------------------------------------------------------------------
# Channel / instrument resolution within a turn
# ---------------------------------------------------------------------------


def channel_token_in_turn(turn: NormalizedTurn) -> Optional[CanonicalToken]:
    """Return the most informative CHANNEL.* token in this turn.

    If a BANK_NAME token is present, prefer treating the channel as
    ``CHANNEL.BANK_CUSTOMER`` (named brand is strictly stronger than
    the bare bank word) but only emit that *if no explicit channel
    token is present in the turn* — an explicit channel token wins.
    """
    for t in turn.canonical_tokens:
        if t.canonical in KNOWN_CHANNELS:
            return t
    return None


def implicit_bank_channel_from_brand(
    turn: NormalizedTurn,
) -> Optional[CanonicalToken]:
    """If the turn names a bank brand but no explicit channel token,
    return the brand token so the caller can treat the channel as
    CHANNEL.BANK_CUSTOMER."""
    for t in turn.canonical_tokens:
        if t.canonical in BANK_NAME_CANONICALS:
            return t
    return None


def instrument_token_in_turn(turn: NormalizedTurn) -> Optional[CanonicalToken]:
    for t in turn.canonical_tokens:
        if t.category == "INSTRUMENT":
            return t
    return None


# ---------------------------------------------------------------------------
# Time anchor extraction
# ---------------------------------------------------------------------------


# Direction-leaning time canonicals. Anything not here is AMBIGUOUS.
_FUTURE_LEANING_TIME = {
    "TIME.NOW",
    "TIME.TODAY_EVENING",
    "TIME.TODAY_AFTERNOON",
    "TIME.TODAY_MORNING",
    "TIME.TODAY_NIGHT",
    "TIME.TOMORROW_MORNING",
    "TIME.TOMORROW_EVENING",
    "TIME.WITHIN_HOURS",
    "TIME.WITHIN_DAYS",
    "TIME.DUE_DATE",
    "TIME.SOON",
    "TIME.LATER",
    "TIME.NEXT_WEEK",
    "TIME.NEXT_MONTH",
}

# TODAY and THIS_WEEK / THIS_MONTH lean future for commitment verbs and
# past for completed claims; treated as ambiguous-bidirectional.
_AMBIGUOUS_TIME_DIRECTION = {
    "TIME.TODAY",
    "TIME.THIS_WEEK",
    "TIME.THIS_MONTH",
    "TIME.TOMORROW_OR_YESTERDAY",
    "TIME.DAY_AFTER_OR_BEFORE",
}


def time_anchor_for_turn(
    turn: NormalizedTurn, prefer_direction: Optional[str] = None
) -> Optional[TimeAnchor]:
    """Return the closest TIME.* canonical in this turn as a TimeAnchor.

    ``prefer_direction`` is one of "PAST", "FUTURE", or None. When set,
    we pick the first time token that matches the requested direction
    (or AMBIGUOUS if none matches exactly). This lets a past-verb rule
    bias toward past-leaning time references, and a future-verb rule
    bias toward future-leaning ones.
    """
    candidates = tokens_with_category(turn.canonical_tokens, "TIME")
    if not candidates:
        return None

    def _direction_for(canon: str) -> str:
        if canon in _FUTURE_LEANING_TIME:
            return "FUTURE"
        if canon in _AMBIGUOUS_TIME_DIRECTION:
            return "AMBIGUOUS"
        return "AMBIGUOUS"

    if prefer_direction:
        for t in candidates:
            if _direction_for(t.canonical) == prefer_direction:
                return TimeAnchor(
                    canonical=t.canonical,
                    surface=t.surface,
                    turn_index=turn.turn_index,
                    direction=_direction_for(t.canonical),
                )

    t = candidates[0]
    return TimeAnchor(
        canonical=t.canonical,
        surface=t.surface,
        turn_index=turn.turn_index,
        direction=_direction_for(t.canonical),
    )


# ---------------------------------------------------------------------------
# Look-back resolvers for cross-turn binding
# ---------------------------------------------------------------------------


def find_recent_customer_channel(
    turns: Sequence[NormalizedTurn], up_to_turn_index: int, window: int = 6
) -> Optional[CanonicalToken]:
    """Walk backwards from ``up_to_turn_index - 1`` over CUSTOMER turns
    only, up to ``window`` turns. Return the first CHANNEL.* canonical
    found. Used to bind a bare commitment verb to the customer's most
    recent channel mention."""
    seen = 0
    for i in range(up_to_turn_index - 1, -1, -1):
        if i >= len(turns):
            continue
        if seen >= window:
            break
        t = turns[i]
        if t.speaker_role != SpeakerRole.CUSTOMER:
            continue
        seen += 1
        ch = channel_token_in_turn(t)
        if ch:
            return ch
    return None


def find_recent_agent_channel(
    turns: Sequence[NormalizedTurn], up_to_turn_index: int, window: int = 3
) -> Optional[CanonicalToken]:
    """Walk backwards from ``up_to_turn_index - 1`` over AGENT turns
    only, up to ``window`` turns. Returns the first CHANNEL.* found.

    Used as a *weaker* fallback than customer-side mentions: an
    agent-set channel context for a customer affirmation."""
    seen = 0
    for i in range(up_to_turn_index - 1, -1, -1):
        if i >= len(turns):
            continue
        if seen >= window:
            break
        t = turns[i]
        if t.speaker_role != SpeakerRole.AGENT:
            continue
        seen += 1
        ch = channel_token_in_turn(t)
        if ch:
            return ch
    return None


def find_recent_pickup_offer_turn(
    turns: Sequence[NormalizedTurn], up_to_turn_index: int, window: int = 5
) -> Optional[NormalizedTurn]:
    """Locate the nearest preceding AGENT turn that contained a
    PICKUP.OFFER or PICKUP.ADDRESS_EXCHANGE canonical."""
    seen = 0
    for i in range(up_to_turn_index - 1, -1, -1):
        if i >= len(turns):
            continue
        if seen >= window:
            break
        t = turns[i]
        if t.speaker_role != SpeakerRole.AGENT:
            continue
        seen += 1
        if any(
            tok.canonical in ("PICKUP.OFFER", "PICKUP.ADDRESS_EXCHANGE")
            for tok in t.canonical_tokens
        ):
            return t
    return None


# ---------------------------------------------------------------------------
# Strength scoring
# ---------------------------------------------------------------------------


def has_intensity_strong(turn: NormalizedTurn) -> bool:
    return any(t.canonical == "INTENSITY.STRONG" for t in turn.canonical_tokens)


def has_intensity_weak(turn: NormalizedTurn) -> bool:
    return any(t.canonical == "INTENSITY.WEAK" for t in turn.canonical_tokens)


def score_commitment_strength(
    *,
    has_future_verb: bool,
    has_weak_future_verb: bool,
    channel_resolved: bool,
    time_resolved: bool,
    intensity_strong: bool,
    intensity_weak: bool,
    bare_affirmation: bool = False,
) -> Strength:
    """Convert structural signals into a discrete commitment strength.

    Order of precedence (highest wins):
      1. INTENSITY.STRONG modifier present → STRONG
      2. Weak-future verb (try/look_into) → WEAK
      3. INTENSITY.WEAK modifier present → WEAK
      4. Bare affirmation following agent prompt → VERY_WEAK
      5. Future verb + channel + time → STRONG
      6. Future verb + (channel OR time) → MEDIUM
      7. Future verb alone → WEAK
      8. None of the above → VERY_WEAK
    """
    if intensity_strong and has_future_verb:
        return Strength.STRONG
    if has_weak_future_verb:
        return Strength.WEAK
    if intensity_weak and has_future_verb:
        return Strength.WEAK
    if bare_affirmation:
        return Strength.VERY_WEAK
    if has_future_verb and channel_resolved and time_resolved:
        return Strength.STRONG
    if has_future_verb and (channel_resolved or time_resolved):
        return Strength.MEDIUM
    if has_future_verb:
        return Strength.WEAK
    return Strength.VERY_WEAK


# ---------------------------------------------------------------------------
# Evidence helpers
# ---------------------------------------------------------------------------


def evidence_from_tokens(
    turn_index: int, tokens: Sequence[CanonicalToken]
) -> Tuple[EventEvidence, ...]:
    return tuple(
        EventEvidence(
            turn_index=turn_index,
            canonical=t.canonical,
            category=t.category,
            surface=t.surface,
            start=t.start,
            end=t.end,
        )
        for t in tokens
    )


def make_evidence(
    turn_index: int, token: CanonicalToken
) -> EventEvidence:
    return EventEvidence(
        turn_index=turn_index,
        canonical=token.canonical,
        category=token.category,
        surface=token.surface,
        start=token.start,
        end=token.end,
    )


# ---------------------------------------------------------------------------
# Aspect helpers
# ---------------------------------------------------------------------------


def aspect_for_canonical(canonical: str) -> Aspect:
    """Map a verb canonical's suffix to an Aspect value."""
    if canonical.endswith(".HABITUAL"):
        return Aspect.HABITUAL
    if canonical == "CAN.MODAL":
        return Aspect.MODAL
    if (
        canonical.endswith(".PAST.PERFECTIVE")
        or canonical.endswith(".PRESENT_PERFECT")
        or canonical.endswith(".PAST")
    ):
        return Aspect.PAST
    if (
        canonical.endswith(".FUTURE")
        or canonical.endswith(".FUTURE.FIRST_PERSON")
        or canonical.endswith(".FUTURE.PLURAL")
        or canonical.endswith(".FUTURE.IMMEDIATE")
        or canonical.endswith(".SUBJUNCTIVE")
    ):
        return Aspect.FUTURE
    return Aspect.UNRESOLVED
