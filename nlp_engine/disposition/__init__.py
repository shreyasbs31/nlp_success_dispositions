"""Disposition layer — DialogState → FinalDispositionDecision.

Responsibilities:
  * Generate candidate dispositions from the dialog state using a
    declarative ``(EventType, Channel, Aspect, Actor) → code``
    mapping table.
  * Score each candidate with an interpretable additive
    ``ConfidenceBreakdown``.
  * Apply dominance policies (PAST > FUTURE, pickup > branch
    precursor) and rank by confidence.
  * Emit a fully-explainable ``FinalDispositionDecision`` with
    decision trace + ambiguity flags.

The decision engine is the **only** module from this package that
consumes raw transcript files (via ``classify_file``); the rest are
pure consumers of upstream phases.

Recency note
------------
``DialogState.latest_commitment`` is still available for inspection
but is NOT used as a decision factor. Strongest commitment wins;
channel switches surface as ambiguity flags but do not flip the
disposition.
"""

from __future__ import annotations

from .confidence_engine import (
    channel_came_from_agent_inheritance,
    event_is_passive,
    score_event_candidate,
    score_fallback_candidate,
    score_state_inferred_candidate,
)
from .decision_engine import (
    classify_dialog_state,
    classify_file,
    classify_normalized,
)
from .disposition_mapper import generate_candidates
from .disposition_models import (
    ASSURED_FAMILY,
    CHANNELS_BY_CODE,
    CONFIDENCE_TUNING,
    DISPOSITION_CATALOG,
    DISPOSITION_CODES,
    MAPPING_RULES,
    PRIOR_TUNING,
    SUBMITTED_FAMILY,
    AmbiguityFlag,
    AmbiguityKind,
    ConfidenceAdjustment,
    ConfidenceBreakdown,
    DecisionStep,
    DecisionTrace,
    DispositionCandidate,
    DispositionCode,
    FinalDispositionDecision,
    MappingRule,
    disposition_name,
    disposition_group,
    family_for_code,
    find_mapping_rule,
)
from .full_scoring import score_all_dispositions
from .reporting import build_nlp_debug_report

__all__ = [
    "ASSURED_FAMILY",
    "AmbiguityFlag",
    "AmbiguityKind",
    "CONFIDENCE_TUNING",
    "ConfidenceAdjustment",
    "ConfidenceBreakdown",
    "CHANNELS_BY_CODE",
    "DISPOSITION_CATALOG",
    "DISPOSITION_CODES",
    "DecisionStep",
    "DecisionTrace",
    "DispositionCandidate",
    "DispositionCode",
    "FinalDispositionDecision",
    "MAPPING_RULES",
    "MappingRule",
    "PRIOR_TUNING",
    "SUBMITTED_FAMILY",
    "channel_came_from_agent_inheritance",
    "build_nlp_debug_report",
    "classify_dialog_state",
    "classify_file",
    "classify_normalized",
    "disposition_name",
    "disposition_group",
    "event_is_passive",
    "family_for_code",
    "find_mapping_rule",
    "generate_candidates",
    "score_all_dispositions",
    "score_event_candidate",
    "score_fallback_candidate",
    "score_state_inferred_candidate",
]
