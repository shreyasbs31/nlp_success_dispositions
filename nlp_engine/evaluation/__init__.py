"""Evaluation layer — measure / test / validate the engine.

This sub-package is NOT part of the production NLP pipeline. It
exists to answer questions about how well the rest of the engine
works:

  * Gold-set labelled corpus (``gold_set``).
  * Accuracy / P / R / F1 / top-K primitives (``metrics``).
  * Confusion matrix + root-cause hints (``confusion_analysis``).
  * Confidence calibration: bins, reliability, ECE / MCE
    (``calibration``).
  * Failure taxonomy + clustering (``failure_analysis``).
  * Human-review routing policies (``review_routing``).
  * Regression baselines + diff (``regression_runner``).
  * Standalone latency / throughput benchmark (``benchmark_runner``).
  * Orchestrator that ties everything together
    (``evaluation_engine``) and produces text + JSON reports
    (``evaluation_reports``).

If you're just classifying transcripts, you never touch this
sub-package. If you're tuning the engine, calibrating thresholds,
or wiring CI regression gates, this is your entry point.
"""

from __future__ import annotations

from .benchmark_runner import (
    BenchmarkResult,
    TranscriptTiming,
    render_text as render_benchmark_text,
    run_benchmark,
    time_transcript,
    to_jsonable as benchmark_to_jsonable,
)
from .calibration import (
    CalibrationReport,
    ConfidenceBin,
    ConfidenceHistogramBin,
    build_calibration_report,
    build_reliability_bins,
    confidence_histogram,
    expected_calibration_error,
    maximum_calibration_error,
)
from .confusion_analysis import (
    ConfusionCell,
    ConfusionPair,
    ConfusionReport,
    build_confusion_report,
    known_collision_pairs,
    matrix_grid,
)
from .evaluation_engine import (
    AgreementKind,
    AmbiguityAnalytics,
    EvaluationRecord,
    EvaluationResult,
    PerformanceProfile,
    build_ambiguity_analytics,
    build_performance_profile,
    filter_records_by_agreement,
    filter_records_by_disposition,
    filter_records_by_flag,
    run_evaluation,
)
from .evaluation_reports import (
    render_json_report,
    render_text_report,
    result_to_jsonable,
)
from .failure_analysis import (
    FailureCase,
    FailureCategory,
    FailureCluster,
    FailureReport,
    OntologyGapSuggestion,
    build_failure_report,
    classify_failure,
)
from .gold_set import (
    GOLD_SET,
    GoldEntry,
    gold_by_id,
    gold_by_path,
    gold_corrected_only,
    gold_disputed,
    gold_label_noise,
)
from .metrics import (
    ConfidenceCorrectness,
    GlobalMetrics,
    PerClassMetric,
    RankingMetrics,
    accuracy,
    confidence_correctness,
    confusion_pairs,
    global_metrics,
    per_class_metrics,
    ranking_metrics,
    top_k_accuracy,
)
from .regression_runner import (
    Baseline,
    BaselineEntry,
    RegressionReport,
    TranscriptDiff,
    baseline_from_jsonable,
    baseline_to_jsonable,
    diff_baselines,
    read_baseline,
    snapshot,
    write_baseline,
)
from .review_routing import (
    ReviewPolicy,
    ReviewRecommendation,
    ReviewVerdict,
    RoutingSummary,
    ThresholdScanPoint,
    route_all,
    route_decision,
    threshold_scan,
)

__all__ = [
    "AgreementKind",
    "AmbiguityAnalytics",
    "Baseline",
    "BaselineEntry",
    "BenchmarkResult",
    "CalibrationReport",
    "ConfidenceBin",
    "ConfidenceCorrectness",
    "ConfidenceHistogramBin",
    "ConfusionCell",
    "ConfusionPair",
    "ConfusionReport",
    "EvaluationRecord",
    "EvaluationResult",
    "FailureCase",
    "FailureCategory",
    "FailureCluster",
    "FailureReport",
    "GOLD_SET",
    "GlobalMetrics",
    "GoldEntry",
    "OntologyGapSuggestion",
    "PerClassMetric",
    "PerformanceProfile",
    "RankingMetrics",
    "RegressionReport",
    "ReviewPolicy",
    "ReviewRecommendation",
    "ReviewVerdict",
    "RoutingSummary",
    "ThresholdScanPoint",
    "TranscriptDiff",
    "TranscriptTiming",
    "accuracy",
    "baseline_from_jsonable",
    "baseline_to_jsonable",
    "benchmark_to_jsonable",
    "build_ambiguity_analytics",
    "build_calibration_report",
    "build_confusion_report",
    "build_failure_report",
    "build_performance_profile",
    "build_reliability_bins",
    "classify_failure",
    "confidence_correctness",
    "confidence_histogram",
    "confusion_pairs",
    "diff_baselines",
    "expected_calibration_error",
    "filter_records_by_agreement",
    "filter_records_by_disposition",
    "filter_records_by_flag",
    "global_metrics",
    "gold_by_id",
    "gold_by_path",
    "gold_corrected_only",
    "gold_disputed",
    "gold_label_noise",
    "known_collision_pairs",
    "matrix_grid",
    "maximum_calibration_error",
    "per_class_metrics",
    "ranking_metrics",
    "read_baseline",
    "render_benchmark_text",
    "render_json_report",
    "render_text_report",
    "result_to_jsonable",
    "route_all",
    "route_decision",
    "run_benchmark",
    "run_evaluation",
    "snapshot",
    "threshold_scan",
    "time_transcript",
    "top_k_accuracy",
    "write_baseline",
]
