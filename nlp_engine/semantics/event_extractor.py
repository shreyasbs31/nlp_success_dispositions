"""event_extractor — NormalizedTranscript → List[SemanticEvent].

The extractor is a flat sequence of small per-rule functions. Each
rule:

  * receives one ``NormalizedTurn`` (with the rest of the transcript
    available via the ``ctx`` argument for cross-turn lookups);
  * emits zero or more ``SemanticEvent`` objects;
  * has its own short docstring describing the rule.

This keeps every rule independently testable. Adding a new rule never
modifies an existing one.

Rule order
----------
Some rules need to inspect events produced by other rules within the
same turn (e.g. a PAYMENT_COMMITMENT rule that *consumes* a PICKUP
acceptance to upgrade its strength). The chosen order is:

    1. Channel mentions (cheap, drives later channel resolution)
    2. Channel refusals
    3. Link sent (agent-side)
    4. Pickup offer (agent-side)
    5. Pickup accept (customer-side, binds to offer)
    6. Address exchange
    7. SI-ECS frames (any speaker)
    8. Payment completion (customer-side past verbs)
    9. Payment commitment (customer-side future verbs)
   10. Advisor-proxy commitment (customer-side proxy verbs)
   11. Affirmations / refusals (residual)

The order is documented here, not encoded in priorities elsewhere, so
a reader can follow the pipeline top-to-bottom in this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from ..preprocessing.canonicalize import CanonicalToken
from .event_models import (
    ADVISOR_PROXY_VERB_CANONICALS,
    FUTURE_PAYMENT_VERB_CANONICALS,
    KNOWN_CHANNELS,
    PAST_PAYMENT_VERB_CANONICALS,
    PICKUP_ACCEPT_CANONICALS,
    PROXY_HABITUAL_CANONICALS,
    WEAK_FUTURE_VERB_CANONICALS,
    Actor,
    Aspect,
    EventEvidence,
    EventType,
    SemanticEvent,
    SIECSKind,
    Strength,
    TimeAnchor,
)
from .event_utils import (
    aspect_for_canonical,
    channel_token_in_turn,
    evidence_from_tokens,
    find_recent_agent_channel,
    find_recent_customer_channel,
    find_recent_pickup_offer_turn,
    has_intensity_strong,
    has_intensity_weak,
    implicit_bank_channel_from_brand,
    instrument_token_in_turn,
    make_evidence,
    score_commitment_strength,
    time_anchor_for_turn,
    tokens_with_canonicals,
)
from ..preprocessing.normalize import NormalizedTranscript, NormalizedTurn
from ..preprocessing.speaker_role import SpeakerRole


# ---------------------------------------------------------------------------
# Extraction context
# ---------------------------------------------------------------------------


@dataclass
class _ExtractCtx:
    """Mutable extraction state passed across rules.

    The only mutable piece is ``_next_event_id``; events themselves
    are frozen at construction. Rules call ``ctx.new_id()`` to get a
    monotonic id."""

    transcript: NormalizedTranscript
    events: List[SemanticEvent]
    _next_event_id: int = 0

    def new_id(self) -> int:
        i = self._next_event_id
        self._next_event_id += 1
        return i

    @property
    def turns(self) -> Tuple[NormalizedTurn, ...]:
        return self.transcript.turns


_RuleFn = Callable[[NormalizedTurn, _ExtractCtx], List[SemanticEvent]]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def extract_events(transcript: NormalizedTranscript) -> Tuple[SemanticEvent, ...]:
    """Run all extraction rules over a normalised transcript and return
    a tuple of immutable events ordered by (source_turn_index, event_id)."""
    ctx = _ExtractCtx(transcript=transcript, events=[])
    rules: Tuple[_RuleFn, ...] = (
        _rule_channel_mentions,
        _rule_channel_refusals,
        _rule_link_sent,
        _rule_pickup_offer,
        _rule_pickup_accept,
        _rule_address_exchange,
        _rule_si_ecs_frames,
        _rule_payment_completed,
        _rule_payment_commitment,
        _rule_advisor_proxy_commitment,
        _rule_si_ecs_implicit_commitment,
        _rule_affirmations,
        _rule_refusals,
    )
    for turn in transcript.turns:
        for rule in rules:
            ctx.events.extend(rule(turn, ctx))
    ctx.events.sort(key=lambda e: (e.source_turn_index, e.event_id))
    return tuple(ctx.events)


# ---------------------------------------------------------------------------
# Rule implementations
# ---------------------------------------------------------------------------


def _rule_channel_mentions(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Emit one CHANNEL_MENTION per distinct channel mentioned in the turn.

    Mentions are weak evidence — they record context, not commitment.
    PAYMENT_COMMITMENT / PAYMENT_COMPLETED extractors will reuse the
    channel string as their ``channel`` attribute.
    """
    out: List[SemanticEvent] = []
    seen: set = set()
    for tok in turn.canonical_tokens:
        if tok.canonical in KNOWN_CHANNELS and tok.canonical not in seen:
            seen.add(tok.canonical)
            out.append(
                SemanticEvent(
                    event_id=ctx.new_id(),
                    event_type=EventType.CHANNEL_MENTION,
                    speaker_role=turn.speaker_role,
                    actor=Actor.CUSTOMER
                    if turn.speaker_role == SpeakerRole.CUSTOMER
                    else Actor.AGENT,
                    source_turn_index=turn.turn_index,
                    source_text=turn.cleaned_text or turn.raw_text,
                    canonical_tokens_used=(tok.canonical,),
                    channel=tok.canonical,
                    evidence=(make_evidence(turn.turn_index, tok),),
                )
            )
    # Implicit bank channel via named brand (e.g. "Saraswat Bank") —
    # only emit if no explicit CHANNEL.* token was already in the turn.
    if not seen:
        brand = implicit_bank_channel_from_brand(turn)
        if brand is not None:
            out.append(
                SemanticEvent(
                    event_id=ctx.new_id(),
                    event_type=EventType.CHANNEL_MENTION,
                    speaker_role=turn.speaker_role,
                    actor=Actor.CUSTOMER
                    if turn.speaker_role == SpeakerRole.CUSTOMER
                    else Actor.AGENT,
                    source_turn_index=turn.turn_index,
                    source_text=turn.cleaned_text or turn.raw_text,
                    canonical_tokens_used=(brand.canonical,),
                    channel="CHANNEL.BANK_CUSTOMER",
                    evidence=(make_evidence(turn.turn_index, brand),),
                    notes="Implicit bank channel from named brand.",
                )
            )
    return out


def _rule_channel_refusals(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Emit CHANNEL_REFUSAL for any REFUSE_CHANNEL.* canonical."""
    out: List[SemanticEvent] = []
    for tok in turn.canonical_tokens:
        if not tok.canonical.startswith("REFUSE_CHANNEL."):
            continue
        # Map REFUSE_CHANNEL.X → corresponding CHANNEL.X canonical name.
        refused_channel = _refused_to_channel(tok.canonical)
        out.append(
            SemanticEvent(
                event_id=ctx.new_id(),
                event_type=EventType.CHANNEL_REFUSAL,
                speaker_role=turn.speaker_role,
                actor=Actor.CUSTOMER
                if turn.speaker_role == SpeakerRole.CUSTOMER
                else Actor.AGENT,
                source_turn_index=turn.turn_index,
                source_text=turn.cleaned_text or turn.raw_text,
                canonical_tokens_used=(tok.canonical,),
                channel=refused_channel,
                strength=Strength.STRONG,
                evidence=(make_evidence(turn.turn_index, tok),),
                notes=f"Refused via {tok.canonical}.",
            )
        )
    return out


_REFUSAL_MAP = {
    "REFUSE_CHANNEL.ONLINE": "CHANNEL.ONLINE_GENERIC",
    "REFUSE_CHANNEL.APP": "CHANNEL.ONLINE_APP",
    "REFUSE_CHANNEL.UPI": "CHANNEL.ONLINE_UPI",
    "REFUSE_CHANNEL.CARD": "CHANNEL.ONLINE_CARD",
    "REFUSE_CHANNEL.BANK": "CHANNEL.BANK_CUSTOMER",
    "REFUSE_CHANNEL.BRANCH": "CHANNEL.BRANCH_GC",
    "REFUSE_CHANNEL.PICKUP": "CHANNEL.PICKUP",
    "REFUSE_CHANNEL.SI_ECS": "CHANNEL.SI_ECS",
    "REFUSE_CHANNEL.CASH": "CHANNEL.CASH_OUTLET",
    "REFUSE_CHANNEL.CHEQUE": None,   # cheque is an instrument not a channel
}


def _refused_to_channel(refusal_canonical: str) -> Optional[str]:
    return _REFUSAL_MAP.get(refusal_canonical)


def _rule_link_sent(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """AGENT mentions a payment link being sent / provided."""
    if turn.speaker_role != SpeakerRole.AGENT:
        return []
    link_tokens = [
        t for t in turn.canonical_tokens if t.canonical == "CHANNEL.ONLINE_LINK"
    ]
    if not link_tokens:
        return []
    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.LINK_SENT,
            speaker_role=SpeakerRole.AGENT,
            actor=Actor.AGENT,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=tuple(t.canonical for t in link_tokens),
            channel="CHANNEL.ONLINE_LINK",
            evidence=evidence_from_tokens(turn.turn_index, link_tokens),
        )
    ]


def _rule_pickup_offer(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """AGENT offers cheque/cash pickup or asks for the address."""
    if turn.speaker_role != SpeakerRole.AGENT:
        return []
    pickup_tokens = [
        t for t in turn.canonical_tokens if t.canonical == "PICKUP.OFFER"
    ]
    if not pickup_tokens:
        return []
    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.PICKUP_OFFER,
            speaker_role=SpeakerRole.AGENT,
            actor=Actor.GCLI_REP,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=tuple(t.canonical for t in pickup_tokens),
            channel="CHANNEL.PICKUP",
            evidence=evidence_from_tokens(turn.turn_index, pickup_tokens),
        )
    ]


def _rule_pickup_accept(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """CUSTOMER accepts pickup via 'भेज दीजिये किसी को' / 'send someone'.

    Binds to the most recent agent PICKUP_OFFER or address-exchange
    turn within a 5-turn window."""
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []
    accept_tokens = tokens_with_canonicals(
        turn.canonical_tokens, PICKUP_ACCEPT_CANONICALS
    )
    if not accept_tokens:
        return []

    prior_offer_turn = find_recent_pickup_offer_turn(
        ctx.turns, turn.turn_index, window=6
    )
    bound_ids: Tuple[int, ...] = ()
    if prior_offer_turn is not None:
        bound_ids = tuple(
            e.event_id
            for e in ctx.events
            if e.source_turn_index == prior_offer_turn.turn_index
            and e.event_type == EventType.PICKUP_OFFER
        )

    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.PICKUP_ACCEPT,
            speaker_role=SpeakerRole.CUSTOMER,
            actor=Actor.CUSTOMER,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=tuple(t.canonical for t in accept_tokens),
            aspect=Aspect.FUTURE,
            channel="CHANNEL.PICKUP",
            evidence=evidence_from_tokens(turn.turn_index, accept_tokens),
            bound_event_ids=bound_ids,
            strength=Strength.STRONG,
        )
    ]


def _rule_address_exchange(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Any speaker volunteers / requests address details (PICKUP.ADDRESS_EXCHANGE)."""
    tokens = [
        t
        for t in turn.canonical_tokens
        if t.canonical == "PICKUP.ADDRESS_EXCHANGE"
    ]
    if not tokens:
        return []
    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.ADDRESS_EXCHANGE,
            speaker_role=turn.speaker_role,
            actor=Actor.CUSTOMER
            if turn.speaker_role == SpeakerRole.CUSTOMER
            else Actor.AGENT,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=tuple(t.canonical for t in tokens),
            channel="CHANNEL.PICKUP",
            evidence=evidence_from_tokens(turn.turn_index, tokens),
        )
    ]


def _rule_si_ecs_frames(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """SI/ECS context — emitted per kind (ACTIVE / FUND / MANDATE / BOUNCING)."""
    out: List[SemanticEvent] = []
    by_kind: dict = {
        "SI_ECS.ACTIVE": SIECSKind.ACTIVE,
        "SI_ECS.FUND_AVAILABLE": SIECSKind.FUND_AVAILABLE,
        "SI_ECS.MANDATE": SIECSKind.MANDATE,
        "SI_ECS.BOUNCING_CHARGE": SIECSKind.BOUNCING,
    }
    seen_kinds: set = set()
    for tok in turn.canonical_tokens:
        kind = by_kind.get(tok.canonical)
        if kind is None or kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        out.append(
            SemanticEvent(
                event_id=ctx.new_id(),
                event_type=EventType.SI_ECS_FRAME,
                speaker_role=turn.speaker_role,
                actor=Actor.CUSTOMER
                if turn.speaker_role == SpeakerRole.CUSTOMER
                else Actor.AGENT,
                source_turn_index=turn.turn_index,
                source_text=turn.cleaned_text or turn.raw_text,
                canonical_tokens_used=(tok.canonical,),
                channel="CHANNEL.SI_ECS",
                si_ecs_kind=kind,
                evidence=(make_evidence(turn.turn_index, tok),),
            )
        )
    return out


def _rule_payment_completed(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """CUSTOMER claims a payment-class action already happened.

    Generic ``HAPPENED.PAST.PERFECTIVE`` ("ho gaya") requires a
    co-occurring payment-context token (channel / premium noun /
    instrument / bank brand) within the same turn; otherwise it could
    be referring to anything ("phone ho gaya"). All other past
    canonicals are payment-specific and emit unconditionally.
    """
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []

    past_tokens = tokens_with_canonicals(
        turn.canonical_tokens, PAST_PAYMENT_VERB_CANONICALS
    )
    if not past_tokens:
        return []

    has_context = _has_payment_context(turn)
    out: List[SemanticEvent] = []
    for verb_token in past_tokens:
        if verb_token.canonical == "HAPPENED.PAST.PERFECTIVE" and not has_context:
            continue

        channel = _resolve_channel_for_turn(turn, ctx)
        instrument = instrument_token_in_turn(turn)
        time_anchor = time_anchor_for_turn(turn, prefer_direction="PAST")

        actor = _actor_for_completion(turn, channel)
        ev_evidence = [make_evidence(turn.turn_index, verb_token)]
        if channel:
            ch_tok = _channel_token_for_channel(turn, channel)
            if ch_tok:
                ev_evidence.append(make_evidence(turn.turn_index, ch_tok))
        if instrument:
            ev_evidence.append(make_evidence(turn.turn_index, instrument))

        out.append(
            SemanticEvent(
                event_id=ctx.new_id(),
                event_type=EventType.PAYMENT_COMPLETED,
                speaker_role=SpeakerRole.CUSTOMER,
                actor=actor,
                source_turn_index=turn.turn_index,
                source_text=turn.cleaned_text or turn.raw_text,
                canonical_tokens_used=tuple(
                    [verb_token.canonical]
                    + ([channel] if channel else [])
                    + ([instrument.canonical] if instrument else [])
                ),
                aspect=Aspect.PAST,
                channel=channel,
                instrument=instrument.canonical if instrument else None,
                time_anchor=time_anchor,
                strength=Strength.STRONG,
                evidence=tuple(ev_evidence),
                notes=_resolution_note(turn, channel, ctx),
            )
        )
    return out


def _rule_payment_commitment(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """CUSTOMER commits a payment-class action in the future."""
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []

    future_tokens = tokens_with_canonicals(
        turn.canonical_tokens, FUTURE_PAYMENT_VERB_CANONICALS
    )
    weak_tokens = tokens_with_canonicals(
        turn.canonical_tokens, WEAK_FUTURE_VERB_CANONICALS
    )
    if not future_tokens and not weak_tokens:
        return []

    # For ambiguous WILL_HAPPEN.FUTURE, require payment context.
    if future_tokens == [
        t for t in future_tokens if t.canonical == "WILL_HAPPEN.FUTURE"
    ] and not _has_payment_context(turn):
        future_tokens = []
        if not weak_tokens:
            return []

    out: List[SemanticEvent] = []
    primary_tokens = future_tokens if future_tokens else weak_tokens
    is_weak = bool(weak_tokens) and not future_tokens

    for verb_token in primary_tokens:
        channel = _resolve_channel_for_turn(turn, ctx)
        instrument = instrument_token_in_turn(turn)
        time_anchor = time_anchor_for_turn(turn, prefer_direction="FUTURE")
        strong = has_intensity_strong(turn)
        weak = has_intensity_weak(turn)
        strength = score_commitment_strength(
            has_future_verb=not is_weak,
            has_weak_future_verb=is_weak,
            channel_resolved=channel is not None,
            time_resolved=time_anchor is not None,
            intensity_strong=strong,
            intensity_weak=weak,
        )
        actor = Actor.CUSTOMER

        ev_evidence = [make_evidence(turn.turn_index, verb_token)]
        if channel:
            ch_tok = _channel_token_for_channel(turn, channel)
            if ch_tok:
                ev_evidence.append(make_evidence(turn.turn_index, ch_tok))
        if instrument:
            ev_evidence.append(make_evidence(turn.turn_index, instrument))

        event_type = (
            EventType.SOFT_COMMITMENT if is_weak else EventType.PAYMENT_COMMITMENT
        )
        out.append(
            SemanticEvent(
                event_id=ctx.new_id(),
                event_type=event_type,
                speaker_role=SpeakerRole.CUSTOMER,
                actor=actor,
                source_turn_index=turn.turn_index,
                source_text=turn.cleaned_text or turn.raw_text,
                canonical_tokens_used=tuple(
                    [verb_token.canonical]
                    + ([channel] if channel else [])
                    + ([instrument.canonical] if instrument else [])
                ),
                aspect=Aspect.FUTURE,
                channel=channel,
                instrument=instrument.canonical if instrument else None,
                time_anchor=time_anchor,
                strength=strength,
                evidence=tuple(ev_evidence),
                notes=_resolution_note(turn, channel, ctx),
            )
        )
    return out


_ADVISOR_CONTEXT_CANONICALS = ("ADVISOR_POSSESSIVE", "CHANNEL.ADVISOR_OWN")


def _rule_advisor_proxy_commitment(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Customer says THEIR OWN advisor will take action.

    Signals:
      * CALL.FUTURE / INSTRUCT.FUTURE / FETCH.FUTURE
      * AND co-occurring advisor context — either ``ADVISOR_POSSESSIVE``
        OR ``CHANNEL.ADVISOR_OWN`` (the longest-match canonicaliser may
        emit either, depending on which lexicon entry wins for a given
        surface form like "मेरा एजेंट") — in the same turn or in any
        prior customer turn within 4 turns.

    Habitual fetch ('ले जाता है') is explicitly NOT a commitment — it
    records routine behaviour, not a fresh future action.
    """
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []

    proxy_tokens = tokens_with_canonicals(
        turn.canonical_tokens, ADVISOR_PROXY_VERB_CANONICALS
    )
    if not proxy_tokens:
        return []

    context_in_turn = any(
        t.canonical in _ADVISOR_CONTEXT_CANONICALS for t in turn.canonical_tokens
    )
    context_recent = context_in_turn or _advisor_context_in_recent_customer_turns(
        ctx.turns, turn.turn_index, window=4
    )
    if not context_recent:
        return []

    out: List[SemanticEvent] = []
    time_anchor = time_anchor_for_turn(turn, prefer_direction="FUTURE")
    strong = has_intensity_strong(turn)
    weak = has_intensity_weak(turn)
    for tok in proxy_tokens:
        strength = score_commitment_strength(
            has_future_verb=True,
            has_weak_future_verb=False,
            channel_resolved=True,           # advisor IS the channel
            time_resolved=time_anchor is not None,
            intensity_strong=strong,
            intensity_weak=weak,
        )
        out.append(
            SemanticEvent(
                event_id=ctx.new_id(),
                event_type=EventType.PAYMENT_COMMITMENT,
                speaker_role=SpeakerRole.CUSTOMER,
                actor=Actor.ADVISOR,
                source_turn_index=turn.turn_index,
                source_text=turn.cleaned_text or turn.raw_text,
                canonical_tokens_used=(tok.canonical, "ADVISOR_POSSESSIVE"),
                aspect=Aspect.FUTURE,
                channel="CHANNEL.ADVISOR_OWN",
                time_anchor=time_anchor,
                strength=strength,
                evidence=(make_evidence(turn.turn_index, tok),),
                notes="Advisor-proxy commitment (actor=ADVISOR).",
            )
        )
    return out


def _rule_si_ecs_implicit_commitment(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Customer commits to keeping funds available for SI/ECS.

    Triggers on customer-side SI_ECS.FUND_AVAILABLE; emits a
    PAYMENT_COMMITMENT(channel=CHANNEL.SI_ECS, aspect=FUTURE). Strength
    depends on intensity modifiers in the same turn.
    """
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []
    fund_tokens = [
        t for t in turn.canonical_tokens if t.canonical == "SI_ECS.FUND_AVAILABLE"
    ]
    if not fund_tokens:
        return []

    time_anchor = time_anchor_for_turn(turn, prefer_direction="FUTURE")
    strong = has_intensity_strong(turn)
    weak = has_intensity_weak(turn)
    strength = score_commitment_strength(
        has_future_verb=True,
        has_weak_future_verb=False,
        channel_resolved=True,
        time_resolved=time_anchor is not None,
        intensity_strong=strong,
        intensity_weak=weak,
    )

    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.PAYMENT_COMMITMENT,
            speaker_role=SpeakerRole.CUSTOMER,
            actor=Actor.SI_ECS_AUTOMATION,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=("SI_ECS.FUND_AVAILABLE",),
            aspect=Aspect.FUTURE,
            channel="CHANNEL.SI_ECS",
            time_anchor=time_anchor,
            strength=strength,
            evidence=evidence_from_tokens(turn.turn_index, fund_tokens),
            notes="SI-ECS implicit commitment via fund-available frame.",
        )
    ]


def _rule_affirmations(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Standalone AFFIRM with no commitment verb in the same turn.

    Two events may be emitted:
      * Always: a VERY_WEAK AFFIRMATION (with optional channel inherited
        from the prior agent prompt).
      * Sometimes: a passive SOFT_COMMITMENT, when the agent had just
        offered a clear payment channel (LINK_SENT, PICKUP_OFFER, or
        a recent CHANNEL_MENTION with a future-leaning context).

    The passive-commitment promotion captures the canonical 0025 Online
    flow where the customer never uses a future verb — the agent says
    "link भेज देती हूँ" and the customer says "ठीक है".
    """
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []
    affirm_tokens = [t for t in turn.canonical_tokens if t.canonical == "AFFIRM"]
    if not affirm_tokens:
        return []
    has_other = any(
        t.canonical != "AFFIRM" and t.category not in ("ACKNOWLEDGE",)
        for t in turn.canonical_tokens
    )
    if has_other:
        return []

    prior_channel = find_recent_agent_channel(ctx.turns, turn.turn_index, window=2)
    channel = prior_channel.canonical if prior_channel else None
    out: List[SemanticEvent] = [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.AFFIRMATION,
            speaker_role=SpeakerRole.CUSTOMER,
            actor=Actor.CUSTOMER,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=("AFFIRM",),
            channel=channel,
            strength=Strength.VERY_WEAK,
            evidence=evidence_from_tokens(turn.turn_index, affirm_tokens),
            notes="Bare affirmation; channel inherited from prior agent prompt.",
        )
    ]

    passive = _maybe_emit_passive_commitment(turn, ctx, affirm_tokens)
    if passive is not None:
        out.append(passive)
    return out


def _maybe_emit_passive_commitment(
    turn: NormalizedTurn,
    ctx: _ExtractCtx,
    affirm_tokens: Sequence[CanonicalToken],
) -> Optional[SemanticEvent]:
    """Promote an agent-offer-then-customer-affirm pair to a SOFT_COMMITMENT.

    Triggered when the most recent agent turn within 2 turns emitted a
    LINK_SENT or PICKUP_OFFER event, or contained a clear channel + a
    future-leaning time anchor. Strength is VERY_WEAK because the
    customer never used a future verb of their own.
    """
    promotion_channel: Optional[str] = None
    for ev in reversed(ctx.events):
        # Look backwards over already-emitted events in this run.
        if ev.source_turn_index >= turn.turn_index:
            continue
        if turn.turn_index - ev.source_turn_index > 2:
            break
        if ev.speaker_role != SpeakerRole.AGENT:
            continue
        if ev.event_type in (EventType.LINK_SENT, EventType.PICKUP_OFFER):
            promotion_channel = ev.channel
            break
    if promotion_channel is None:
        return None

    time_anchor = time_anchor_for_turn(turn, prefer_direction="FUTURE")
    return SemanticEvent(
        event_id=ctx.new_id(),
        event_type=EventType.SOFT_COMMITMENT,
        speaker_role=SpeakerRole.CUSTOMER,
        actor=Actor.CUSTOMER,
        source_turn_index=turn.turn_index,
        source_text=turn.cleaned_text or turn.raw_text,
        canonical_tokens_used=("AFFIRM",),
        aspect=Aspect.FUTURE,
        channel=promotion_channel,
        time_anchor=time_anchor,
        strength=Strength.VERY_WEAK,
        evidence=evidence_from_tokens(turn.turn_index, affirm_tokens),
        notes=(
            "Passive commitment: customer affirmed an agent offer on "
            f"{promotion_channel} without using a future verb."
        ),
    )


def _rule_refusals(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> List[SemanticEvent]:
    """Standalone NEGATE not already captured by CHANNEL_REFUSAL."""
    if turn.speaker_role != SpeakerRole.CUSTOMER:
        return []
    if any(t.canonical.startswith("REFUSE_CHANNEL.") for t in turn.canonical_tokens):
        return []
    negate_tokens = [t for t in turn.canonical_tokens if t.canonical == "NEGATE"]
    if not negate_tokens:
        return []
    has_other = any(
        t.canonical != "NEGATE" and t.category not in ("ACKNOWLEDGE",)
        for t in turn.canonical_tokens
    )
    if has_other:
        return []
    return [
        SemanticEvent(
            event_id=ctx.new_id(),
            event_type=EventType.REFUSAL,
            speaker_role=SpeakerRole.CUSTOMER,
            actor=Actor.CUSTOMER,
            source_turn_index=turn.turn_index,
            source_text=turn.cleaned_text or turn.raw_text,
            canonical_tokens_used=("NEGATE",),
            strength=Strength.WEAK,
            evidence=evidence_from_tokens(turn.turn_index, negate_tokens),
            notes="Standalone refusal (no channel target).",
        )
    ]


# ---------------------------------------------------------------------------
# Helpers used across rules
# ---------------------------------------------------------------------------


_PAYMENT_CONTEXT_CATEGORIES = ("CHANNEL", "INSTRUMENT", "BANK_NAME", "PREMIUM_NOUN")


def _has_payment_context(turn: NormalizedTurn) -> bool:
    return any(
        t.category in _PAYMENT_CONTEXT_CATEGORIES
        or t.canonical == "ADVISOR_POSSESSIVE"
        for t in turn.canonical_tokens
    )


def _resolve_channel_for_turn(
    turn: NormalizedTurn, ctx: _ExtractCtx
) -> Optional[str]:
    """Resolve the channel for a commitment / completion verb in this turn.

    Priority:
      1. Explicit CHANNEL.* token in the same turn.
      2. BANK_NAME in the same turn → CHANNEL.BANK_CUSTOMER.
      3. ADVISOR_POSSESSIVE in the same turn → CHANNEL.ADVISOR_OWN.
      4. Most recent customer-side CHANNEL.* in the prior 6 customer turns.
      5. Most recent agent-side CHANNEL.* in the prior 3 agent turns
         (weakest fallback) — but ONLY if the current customer turn has
         no NEGATE token. If the customer is contradicting the agent
         ("नहीं नहीं नहीं कैश"), the agent's just-mentioned channel is
         exactly what the customer is rejecting.
      6. None — leave UNRESOLVED so Phase 4 can decide what to do.
    """
    tok = channel_token_in_turn(turn)
    if tok:
        return tok.canonical
    brand = implicit_bank_channel_from_brand(turn)
    if brand:
        return "CHANNEL.BANK_CUSTOMER"
    if any(t.canonical == "ADVISOR_POSSESSIVE" for t in turn.canonical_tokens):
        return "CHANNEL.ADVISOR_OWN"
    customer_back = find_recent_customer_channel(
        ctx.turns, turn.turn_index, window=6
    )
    if customer_back:
        return customer_back.canonical
    has_negate = any(t.canonical == "NEGATE" for t in turn.canonical_tokens)
    if has_negate:
        return None
    agent_back = find_recent_agent_channel(ctx.turns, turn.turn_index, window=3)
    if agent_back:
        return agent_back.canonical
    return None


def _channel_token_for_channel(
    turn: NormalizedTurn, channel_name: str
) -> Optional[CanonicalToken]:
    for t in turn.canonical_tokens:
        if t.canonical == channel_name:
            return t
    return None


def _actor_for_completion(
    turn: NormalizedTurn, channel: Optional[str]
) -> Actor:
    if channel == "CHANNEL.ADVISOR_OWN":
        return Actor.ADVISOR
    if channel == "CHANNEL.SI_ECS":
        return Actor.SI_ECS_AUTOMATION
    if channel == "CHANNEL.PICKUP":
        return Actor.GCLI_REP
    if channel == "CHANNEL.GCLI_REP_OTHER":
        return Actor.GCLI_REP
    return Actor.CUSTOMER


def _advisor_context_in_recent_customer_turns(
    turns: Sequence[NormalizedTurn], up_to: int, window: int = 4
) -> bool:
    seen = 0
    for i in range(up_to - 1, -1, -1):
        if seen >= window:
            break
        t = turns[i]
        if t.speaker_role != SpeakerRole.CUSTOMER:
            continue
        seen += 1
        if any(
            tok.canonical in _ADVISOR_CONTEXT_CANONICALS
            for tok in t.canonical_tokens
        ):
            return True
    return False


def _resolution_note(
    turn: NormalizedTurn, channel: Optional[str], ctx: _ExtractCtx
) -> str:
    if channel is None:
        return "Channel UNRESOLVED."
    if channel_token_in_turn(turn) is not None:
        return "Channel resolved in-turn."
    if implicit_bank_channel_from_brand(turn) is not None:
        return "Channel resolved via named bank brand in-turn."
    if any(t.canonical == "ADVISOR_POSSESSIVE" for t in turn.canonical_tokens):
        return "Channel resolved via ADVISOR_POSSESSIVE in-turn."
    if find_recent_customer_channel(ctx.turns, turn.turn_index, 6):
        return "Channel inherited from earlier customer turn."
    if find_recent_agent_channel(ctx.turns, turn.turn_index, 3):
        return "Channel inherited (weakly) from prior agent turn."
    return ""
