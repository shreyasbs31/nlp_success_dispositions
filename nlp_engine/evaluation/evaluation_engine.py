"""evaluation_engine — orchestrator that runs the engine on a gold set.

This module wires together:

  * the Phase 2/3/4 pipeline (``classify_file`` → ``FinalDispositionDecision``),
  * the gold set (``gold_set.py``),
  * the metrics primitives (``metrics.py``),
  * confusion analysis (``confusion_analysis.py``),
  * calibration (``calibration.py``),
  * failure analysis (``failure_analysis.py``),
  * routing (``review_routing.py``), and
  * regression diffing (``regression_runner.py``).

The output is an ``EvaluationResult`` — a single immutable object
that the report module renders to text or JSON.

The engine intentionally:

  * Records BOTH agreement-with-original and agreement-with-corrected,
  * preserves the full ``FinalDispositionDecision`` per transcript
    (no silent discards),
  * runs in-process (no subprocesses, no network),
  * times each transcript individually for the performance section.

Phase 5 NEVER mutates Phase 1-4 outputs. Everything here is consumer-
only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from .calibration import CalibrationReport, build_calibration_report
from .confusion_analysis import ConfusionReport, build_confusion_report
from ..disposition.decision_engine import classify_file
from ..semantics.dialog_state import build_dialog_state
from ..disposition.disposition_models import (
    DISPOSITION_CATALOG,
    FinalDispositionDecision,
)
from ..semantics.event_extractor import extract_events
from .failure_analysis import (
    FailureCase,
    FailureReport,
    build_failure_report,
    classify_failure,
)
from .gold_set import GOLD_SET, GoldEntry
from .metrics import (
    ConfidenceCorrectness,
    GlobalMetrics,
    PerClassMetric,
    RankingMetrics,
    confidence_correctness,
    global_metrics,
    per_class_metrics,
    ranking_metrics,
)
from ..preprocessing.normalize import normalize_file
from .review_routing import (
    ReviewPolicy,
    RoutingSummary,
    ThresholdScanPoint,
    route_all,
    threshold_scan,
)


# ---------------------------------------------------------------------------
# Per-transcript record
# ---------------------------------------------------------------------------


class AgreementKind(str, Enum):
    """How the engine's prediction relates to the gold labels."""

    AGREES_BOTH = "AGREES_BOTH"
    """Engine matches both original and corrected."""

    LABEL_NOISE = "LABEL_NOISE"
    """Engine matches corrected; original was wrong."""

    TRUE_ERROR = "TRUE_ERROR"
    """Engine matches neither original nor corrected."""

    DISPUTED = "DISPUTED"
    """corrected_label is None — gold set acknowledges genuine
    ambiguity. Engine's prediction is recorded but not scored as
    right/wrong."""


@dataclass(frozen=True)
class EvaluationRecord:
    """One transcript's evaluation result."""

    transcript_id: str
    file_path: str
    original_label: str
    corrected_label: Optional[str]
    predicted_label: str
    predicted_name: str
    confidence: float
    ranked_candidates: Tuple[str, ...]
    ambiguity_flag_kinds: Tuple[str, ...]
    agreement: AgreementKind
    elapsed_ms: float
    decision: FinalDispositionDecision
    # Lazy-built when needed: full failure case, if applicable.
    failure_case: Optional[FailureCase]


# ---------------------------------------------------------------------------
# Performance profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerformanceProfile:
    """End-to-end latency / throughput summary."""

    n_transcripts: int
    total_elapsed_ms: float
    mean_elapsed_ms: float
    p50_elapsed_ms: float
    p95_elapsed_ms: float
    p99_elapsed_ms: float
    min_elapsed_ms: float
    max_elapsed_ms: float
    transcripts_per_second: float


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    # Nearest-rank percentile — simple and matches standard P95 reports.
    idx = max(0, min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def build_performance_profile(records: Sequence[EvaluationRecord]) -> PerformanceProfile:
    times = [r.elapsed_ms for r in records]
    if not times:
        return PerformanceProfile(
            n_transcripts=0,
            total_elapsed_ms=0.0,
            mean_elapsed_ms=0.0,
            p50_elapsed_ms=0.0,
            p95_elapsed_ms=0.0,
            p99_elapsed_ms=0.0,
            min_elapsed_ms=0.0,
            max_elapsed_ms=0.0,
            transcripts_per_second=0.0,
        )
    total = sum(times)
    return PerformanceProfile(
        n_transcripts=len(times),
        total_elapsed_ms=total,
        mean_elapsed_ms=total / len(times),
        p50_elapsed_ms=_percentile(times, 50),
        p95_elapsed_ms=_percentile(times, 95),
        p99_elapsed_ms=_percentile(times, 99),
        min_elapsed_ms=min(times),
        max_elapsed_ms=max(times),
        transcripts_per_second=(len(times) / (total / 1000.0)) if total > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Ambiguity analytics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmbiguityAnalytics:
    """How often each ambiguity flag fires across the gold set."""

    counts: Dict[str, int]
    rate: Dict[str, float]
    n_with_any_flag: int
    n_total: int


def build_ambiguity_analytics(records: Sequence[EvaluationRecord]) -> AmbiguityAnalytics:
    counts: Dict[str, int] = {}
    with_any = 0
    for r in records:
        if r.ambiguity_flag_kinds:
            with_any += 1
        for f in r.ambiguity_flag_kinds:
            counts[f] = counts.get(f, 0) + 1
    n = len(records)
    rate = {k: (v / n) if n else 0.0 for k, v in counts.items()}
    return AmbiguityAnalytics(
        counts=dict(sorted(counts.items())),
        rate=dict(sorted(rate.items())),
        n_with_any_flag=with_any,
        n_total=n,
    )


# ---------------------------------------------------------------------------
# Full evaluation result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationResult:
    """Bundle returned by ``run_evaluation``."""

    records: Tuple[EvaluationRecord, ...]
    # Two parallel metric sets — one against each label dimension.
    metrics_vs_original: GlobalMetrics
    metrics_vs_corrected: GlobalMetrics
    per_class_vs_corrected: Tuple[PerClassMetric, ...]
    per_class_vs_original: Tuple[PerClassMetric, ...]
    ranking_vs_corrected: RankingMetrics
    confidence_correctness_vs_corrected: ConfidenceCorrectness
    confusion_vs_corrected: ConfusionReport
    confusion_vs_original: ConfusionReport
    calibration_vs_corrected: CalibrationReport
    ambiguity_analytics: AmbiguityAnalytics
    failure_report: FailureReport
    routing_summary: RoutingSummary
    threshold_scan: Tuple[ThresholdScanPoint, ...]
    performance: PerformanceProfile
    # Disagreement rate
    n_label_noise: int
    n_true_errors: int
    n_disputed: int


# ---------------------------------------------------------------------------
# Core run loop
# ---------------------------------------------------------------------------


def _classify_with_timing(
    entry: GoldEntry,
) -> Tuple[FinalDispositionDecision, float]:
    """Run the pipeline and return (decision, elapsed_ms)."""
    t0 = time.perf_counter()
    decision = classify_file(entry.file_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return decision, elapsed_ms


def _classify_with_state_and_timing(
    entry: GoldEntry,
):
    """Variant that also returns the DialogState (needed for failure
    analysis). Slightly more work but only paid for failures."""
    t0 = time.perf_counter()
    nt = normalize_file(entry.file_path)
    events = extract_events(nt)
    state = build_dialog_state(events)
    from ..disposition.decision_engine import classify_dialog_state

    decision = classify_dialog_state(state)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return decision, state, elapsed_ms


def _agreement_for(
    *,
    original: str,
    corrected: Optional[str],
    predicted: str,
) -> AgreementKind:
    if corrected is None:
        return AgreementKind.DISPUTED
    if predicted == corrected and predicted == original:
        return AgreementKind.AGREES_BOTH
    if predicted == corrected and predicted != original:
        return AgreementKind.LABEL_NOISE
    return AgreementKind.TRUE_ERROR


def run_evaluation(
    *,
    gold_set: Sequence[GoldEntry] = GOLD_SET,
    review_policy: ReviewPolicy = ReviewPolicy(),
    threshold_scan_points: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90),
    calibration_bins: int = 10,
) -> EvaluationResult:
    """Run the full Phase 5 evaluation on a gold set.

    Steps:
      1. Classify every transcript, timing each.
      2. Compute metrics against both label dimensions.
      3. Run confusion / calibration / ambiguity / failure / routing
         / regression-aware analyses.
      4. Bundle everything into an ``EvaluationResult``.
    """
    records: List[EvaluationRecord] = []

    for entry in gold_set:
        decision, state, elapsed_ms = _classify_with_state_and_timing(entry)
        ranked = tuple(c.code for c in decision.candidates)
        flag_kinds = tuple(f.kind.value for f in decision.ambiguity_flags)
        agreement = _agreement_for(
            original=entry.original_label,
            corrected=entry.corrected_label,
            predicted=decision.disposition_code,
        )
        failure_case = classify_failure(
            transcript_id=entry.transcript_id,
            original_label=entry.original_label,
            corrected_label=entry.corrected_label,
            predicted_label=decision.disposition_code,
            confidence=decision.confidence,
            decision=decision,
            state=state,
        )
        records.append(
            EvaluationRecord(
                transcript_id=entry.transcript_id,
                file_path=entry.file_path,
                original_label=entry.original_label,
                corrected_label=entry.corrected_label,
                predicted_label=decision.disposition_code,
                predicted_name=decision.disposition_name,
                confidence=decision.confidence,
                ranked_candidates=ranked,
                ambiguity_flag_kinds=flag_kinds,
                agreement=agreement,
                elapsed_ms=elapsed_ms,
                decision=decision,
                failure_case=failure_case,
            )
        )

    # ---- Metric inputs ------------------------------------------------
    all_codes = tuple(DISPOSITION_CATALOG.keys())
    y_pred = [r.predicted_label for r in records]
    y_true_original = [r.original_label for r in records]
    y_true_corrected: List[Optional[str]] = [
        r.corrected_label for r in records
    ]
    transcript_ids = [r.transcript_id for r in records]
    confidences = [r.confidence for r in records]
    ranked_lists = [list(r.ranked_candidates) for r in records]

    # ---- Global metrics ----------------------------------------------
    metrics_corrected = global_metrics(y_true_corrected, y_pred, all_codes)
    metrics_original = global_metrics(y_true_original, y_pred, all_codes)
    pc_corrected = per_class_metrics(y_true_corrected, y_pred, all_codes)
    pc_original = per_class_metrics(y_true_original, y_pred, all_codes)
    ranking_corrected = ranking_metrics(y_true_corrected, ranked_lists)
    conf_corr_corrected = confidence_correctness(
        y_true_corrected, y_pred, confidences
    )

    # ---- Confusion ----------------------------------------------------
    confusion_corrected = build_confusion_report(
        y_true_corrected, y_pred, transcript_ids
    )
    confusion_original = build_confusion_report(
        y_true_original, y_pred, transcript_ids
    )

    # ---- Calibration --------------------------------------------------
    calibration_corrected = build_calibration_report(
        y_true_corrected,
        y_pred,
        confidences,
        n_bins=calibration_bins,
    )

    # ---- Ambiguity analytics -----------------------------------------
    ambig = build_ambiguity_analytics(records)

    # ---- Failure clustering ------------------------------------------
    failure_cases = tuple(r.failure_case for r in records if r.failure_case)
    failure_report = build_failure_report(failure_cases)

    # ---- Routing ------------------------------------------------------
    decisions_pairs = [(r.transcript_id, r.decision) for r in records]
    routing_summary = route_all(decisions_pairs, review_policy)
    thr_scan = threshold_scan(
        decisions_pairs,
        thresholds=tuple(threshold_scan_points),
        base_policy=review_policy,
    )

    # ---- Performance --------------------------------------------------
    perf = build_performance_profile(records)

    # ---- Disagreement counts ----------------------------------------
    n_label_noise = sum(
        1 for r in records if r.agreement == AgreementKind.LABEL_NOISE
    )
    n_true_errors = sum(
        1 for r in records if r.agreement == AgreementKind.TRUE_ERROR
    )
    n_disputed = sum(
        1 for r in records if r.agreement == AgreementKind.DISPUTED
    )

    return EvaluationResult(
        records=tuple(records),
        metrics_vs_corrected=metrics_corrected,
        metrics_vs_original=metrics_original,
        per_class_vs_corrected=pc_corrected,
        per_class_vs_original=pc_original,
        ranking_vs_corrected=ranking_corrected,
        confidence_correctness_vs_corrected=conf_corr_corrected,
        confusion_vs_corrected=confusion_corrected,
        confusion_vs_original=confusion_original,
        calibration_vs_corrected=calibration_corrected,
        ambiguity_analytics=ambig,
        failure_report=failure_report,
        routing_summary=routing_summary,
        threshold_scan=thr_scan,
        performance=perf,
        n_label_noise=n_label_noise,
        n_true_errors=n_true_errors,
        n_disputed=n_disputed,
    )


# ---------------------------------------------------------------------------
# Subset filters (useful for sub-evaluations)
# ---------------------------------------------------------------------------


def filter_records_by_disposition(
    records: Sequence[EvaluationRecord],
    code: str,
    *,
    against: str = "corrected",
) -> Tuple[EvaluationRecord, ...]:
    """Return records whose true label (corrected or original) equals
    ``code``."""
    if against == "corrected":
        return tuple(r for r in records if r.corrected_label == code)
    if against == "original":
        return tuple(r for r in records if r.original_label == code)
    raise ValueError(f"against must be 'corrected' or 'original', got {against!r}")


def filter_records_by_flag(
    records: Sequence[EvaluationRecord], flag_value: str
) -> Tuple[EvaluationRecord, ...]:
    """Return records carrying the supplied ambiguity flag value."""
    return tuple(r for r in records if flag_value in r.ambiguity_flag_kinds)


def filter_records_by_agreement(
    records: Sequence[EvaluationRecord], kind: AgreementKind
) -> Tuple[EvaluationRecord, ...]:
    return tuple(r for r in records if r.agreement == kind)
