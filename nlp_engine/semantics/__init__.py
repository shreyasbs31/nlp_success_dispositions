"""Semantics layer — NormalizedTranscript → DialogState.

Responsibilities:
  * Walk canonicalised turns and emit ``SemanticEvent`` objects
    (payment commitments, channel mentions, refusals, pickup
    interactions, SI-ECS frames, etc.) — each event tied to a
    specific span of text.
  * Aggregate the event stream into a ``DialogState`` that captures
    the conversation's overall semantic state: channel commitments,
    refusals, pickup status, SI-ECS state, recorded conflicts.

The output of this layer is what the disposition layer consumes.
Anything Phase 5 needs about *what the customer actually meant*
comes from here.
"""

from __future__ import annotations

from .dialog_state import build_dialog_state, evolve_state
from .event_extractor import extract_events
from .event_models import (
    Actor,
    Aspect,
    ChannelState,
    Conflict,
    ConflictKind,
    DialogState,
    EventEvidence,
    EventType,
    PickupState,
    SemanticEvent,
    SIECSKind,
    SIECSState,
    Strength,
    TimeAnchor,
)

__all__ = [
    "Actor",
    "Aspect",
    "ChannelState",
    "Conflict",
    "ConflictKind",
    "DialogState",
    "EventEvidence",
    "EventType",
    "PickupState",
    "SemanticEvent",
    "SIECSKind",
    "SIECSState",
    "Strength",
    "TimeAnchor",
    "build_dialog_state",
    "evolve_state",
    "extract_events",
]
