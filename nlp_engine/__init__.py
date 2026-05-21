"""nlp_engine — transcript-based NLP disposition classification engine.

This package is organised by **utility**:

    nlp_engine/
    ├── preprocessing/     Raw transcript  → NormalizedTranscript
    ├── semantics/         NormalizedTranscript → DialogState
    ├── disposition/       DialogState     → FinalDispositionDecision
    └── evaluation/        Measure / calibrate / validate

Each sub-package exposes its public API via its own ``__init__.py``.

This top-level module re-exports the most common entry points so
external callers can write::

    from nlp_engine import classify_file
    decision = classify_file("path/to/transcript.txt")
    print(decision.disposition_code, decision.confidence)

For lower-level work import directly from a sub-package::

    from nlp_engine.preprocessing import normalize_file
    from nlp_engine.semantics import extract_events, build_dialog_state
    from nlp_engine.disposition import classify_dialog_state
    from nlp_engine.evaluation import run_evaluation, render_text_report

If you're new to the engine, start with ``examples/run_classify.py``
or the project README.
"""

from __future__ import annotations

__version__ = "0.6.0"

from .disposition import (
    AmbiguityFlag,
    AmbiguityKind,
    ConfidenceBreakdown,
    DispositionCandidate,
    FinalDispositionDecision,
    build_nlp_debug_report,
    classify_dialog_state,
    classify_file,
    classify_normalized,
    score_all_dispositions,
)
from .preprocessing import (
    NormalizedTranscript,
    NormalizedTurn,
    canonicalize,
    normalize_file,
    normalize_text,
    parse_transcript_file,
    parse_transcript_text,
)
from .semantics import (
    DialogState,
    SemanticEvent,
    build_dialog_state,
    extract_events,
)

__all__ = [
    "AmbiguityFlag",
    "AmbiguityKind",
    "ConfidenceBreakdown",
    "DialogState",
    "DispositionCandidate",
    "FinalDispositionDecision",
    "NormalizedTranscript",
    "NormalizedTurn",
    "SemanticEvent",
    "build_dialog_state",
    "build_nlp_debug_report",
    "canonicalize",
    "classify_dialog_state",
    "classify_file",
    "classify_normalized",
    "extract_events",
    "normalize_file",
    "normalize_text",
    "parse_transcript_file",
    "parse_transcript_text",
    "score_all_dispositions",
]
