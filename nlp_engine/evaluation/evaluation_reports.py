"""evaluation_reports — render EvaluationResult to text / JSON.

Two output formats:

  * ``render_text_report(result)``   — human-readable Markdown-flavoured
    text. Designed to be readable in a terminal AND viewable as
    Markdown when piped to a `.md` file.

  * ``result_to_jsonable(result)``   — JSON-serialisable dict, ready to
    ``json.dumps`` for downstream tooling.

The renderer is intentionally pure: no I/O, no environment access.
Callers (e.g. ``examples/run_evaluate.py``) handle file writes.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List

from .calibration import CalibrationReport, ConfidenceBin
from .confusion_analysis import (
    ConfusionPair,
    ConfusionReport,
    matrix_grid,
)
from .evaluation_engine import (
    AgreementKind,
    AmbiguityAnalytics,
    EvaluationRecord,
    EvaluationResult,
    PerformanceProfile,
)
from .failure_analysis import (
    FailureCase,
    FailureCategory,
    FailureCluster,
    FailureReport,
)
from .metrics import (
    ConfidenceCorrectness,
    GlobalMetrics,
    PerClassMetric,
    RankingMetrics,
)
from .review_routing import (
    ReviewRecommendation,
    RoutingSummary,
    ThresholdScanPoint,
)


# ---------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------


def render_text_report(result: EvaluationResult) -> str:
    sections: List[str] = []
    sections.append(_header("Phase 5 Evaluation Report"))
    sections.append(_section_overview(result))
    sections.append(_section_per_transcript(result))
    sections.append(_section_global_metrics(result))
    sections.append(_section_per_class(result))
    sections.append(_section_ranking(result))
    sections.append(_section_confidence_correctness(result))
    sections.append(_section_confusion(result))
    sections.append(_section_calibration(result))
    sections.append(_section_ambiguity(result))
    sections.append(_section_failures(result))
    sections.append(_section_routing(result))
    sections.append(_section_threshold_scan(result))
    sections.append(_section_performance(result))
    sections.append(_section_production_readiness(result))
    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _header(title: str) -> str:
    return f"# {title}"


def _h2(title: str) -> str:
    return f"## {title}"


def _h3(title: str) -> str:
    return f"### {title}"


def _bullet(s: str) -> str:
    return f"- {s}"


def _kv(k: str, v: Any) -> str:
    return f"- **{k}**: {v}"


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _percent_bar(x: float, width: int = 20) -> str:
    fill = max(0, min(width, int(round(x * width))))
    return "[" + "#" * fill + "-" * (width - fill) + "]"


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _section_overview(r: EvaluationResult) -> str:
    rec = r.records
    out = [_h2("Overview")]
    out.append(_kv("Total transcripts", len(rec)))
    out.append(_kv("Disputed (corrected_label=None)", r.n_disputed))
    out.append(_kv("Label-noise cases (engine matched corrected, not original)", r.n_label_noise))
    out.append(_kv("True errors (engine matched neither)", r.n_true_errors))
    return "\n".join(out)


def _section_per_transcript(r: EvaluationResult) -> str:
    out = [_h2("Per-transcript verdicts")]
    out.append("```")
    out.append(
        f"{'ID':10s}  {'ORIG':5s}  {'CORR':5s}  {'PRED':5s}  "
        f"{'CONF':5s}  {'AGREE':12s}  FLAGS"
    )
    out.append("-" * 78)
    for rec in r.records:
        corr = rec.corrected_label or "—"
        flags = ",".join(rec.ambiguity_flag_kinds) or "-"
        out.append(
            f"{rec.transcript_id:10s}  {rec.original_label:5s}  "
            f"{corr:5s}  {rec.predicted_label:5s}  "
            f"{rec.confidence:.2f}  {rec.agreement.value:12s}  {flags}"
        )
    out.append("```")
    return "\n".join(out)


def _section_global_metrics(r: EvaluationResult) -> str:
    out = [_h2("Global metrics")]
    out.append(_h3("Vs corrected labels (headline correctness)"))
    out.extend(_render_global(r.metrics_vs_corrected))
    out.append("")
    out.append(_h3("Vs original (filename) labels"))
    out.extend(_render_global(r.metrics_vs_original))
    out.append("")
    out.append(_h3("Disagreement gap"))
    gap = r.metrics_vs_corrected.accuracy - r.metrics_vs_original.accuracy
    out.append(_kv(
        "Accuracy gap (corrected − original)",
        f"{gap:+.3f} ({_pct(gap)})",
    ))
    out.append(_kv(
        "Interpretation",
        "Positive gap = the filename labels are noisier than the engine.",
    ))
    return "\n".join(out)


def _render_global(g: GlobalMetrics) -> List[str]:
    return [
        _kv("Accuracy", f"{_pct(g.accuracy)} ({g.n_correct}/{g.n_samples})"),
        _kv("Macro precision", f"{g.macro_precision:.3f}"),
        _kv("Macro recall", f"{g.macro_recall:.3f}"),
        _kv("Macro F1", f"{g.macro_f1:.3f}"),
    ]


def _section_per_class(r: EvaluationResult) -> str:
    out = [_h2("Per-disposition metrics (vs corrected)")]
    out.append("```")
    out.append(
        f"{'CODE':5s}  {'PREC':5s}  {'REC':5s}  {'F1':5s}  "
        f"{'SUPP':4s}  {'PRED':4s}  {'TP':4s}"
    )
    out.append("-" * 50)
    for m in r.per_class_vs_corrected:
        out.append(
            f"{m.code:5s}  {m.precision:.2f}   {m.recall:.2f}   "
            f"{m.f1:.2f}   {m.support:4d}  {m.predicted:4d}  "
            f"{m.true_positives:4d}"
        )
    out.append("```")
    return "\n".join(out)


def _section_ranking(r: EvaluationResult) -> str:
    rm = r.ranking_vs_corrected
    out = [_h2("Top-K accuracy (vs corrected)")]
    out.append(_kv("Top-1", _pct(rm.top_1)))
    out.append(_kv("Top-2", _pct(rm.top_2)))
    out.append(_kv("Top-3", _pct(rm.top_3)))
    out.append(_kv("N samples", rm.n_samples))
    return "\n".join(out)


def _section_confidence_correctness(r: EvaluationResult) -> str:
    cc = r.confidence_correctness_vs_corrected
    out = [_h2("Confidence vs correctness")]
    out.append(_kv("N correct", cc.n_correct))
    out.append(_kv("N incorrect", cc.n_incorrect))
    out.append(_kv("Mean confidence (overall)", f"{cc.mean_confidence_overall:.3f}"))
    if cc.n_correct > 0:
        out.append(_kv(
            "Mean confidence on correct predictions",
            f"{cc.mean_confidence_correct:.3f}",
        ))
    if cc.n_incorrect > 0:
        out.append(_kv(
            "Mean confidence on incorrect predictions",
            f"{cc.mean_confidence_incorrect:.3f}",
        ))

    if cc.n_incorrect == 0:
        verdict = (
            "No incorrect predictions in the scored subset; confidence "
            "signal cannot be evaluated. Re-check once the gold set "
            "contains at least one engine miss."
        )
    elif cc.n_correct == 0:
        verdict = (
            "No correct predictions in the scored subset; every "
            "prediction is wrong. The engine is fundamentally broken "
            "on this gold set — debug before trusting any other metric."
        )
    else:
        diff = cc.mean_confidence_correct - cc.mean_confidence_incorrect
        if diff > 0.05:
            verdict = (
                "Healthy — correct predictions are notably higher-"
                "confidence than incorrect ones."
            )
        elif diff > 0:
            verdict = (
                "Weak signal — correct predictions are only marginally "
                "higher-confidence than incorrect ones."
            )
        elif diff < -0.05:
            verdict = (
                "**Warning** — incorrect predictions are notably higher-"
                "confidence than correct ones (confidence is "
                "anti-correlated with correctness)."
            )
        else:
            verdict = (
                "Roughly equal — confidence does not discriminate "
                "correct from incorrect predictions."
            )
    out.append(_kv("Verdict", verdict))
    return "\n".join(out)


def _section_confusion(r: EvaluationResult) -> str:
    out = [_h2("Confusion analysis")]
    out.append(_h3("Top off-diagonal pairs (vs corrected)"))
    out.append(_render_pairs(r.confusion_vs_corrected.top_pairs))
    out.append(_h3("Confusion matrix (vs corrected)"))
    out.append(_render_matrix(r.confusion_vs_corrected))
    return "\n".join(out)


def _render_pairs(pairs: Iterable[ConfusionPair]) -> str:
    pairs = list(pairs)
    if not pairs:
        return "_No off-diagonal cells; perfect classification on the scored subset._"
    out = ["```"]
    out.append(
        f"{'TRUE':5s}  {'PRED':5s}  {'N':3s}  {'EXP?':5s}  HINT / TRANSCRIPTS"
    )
    out.append("-" * 78)
    for p in pairs:
        expected = "yes" if p.expected else "no"
        hint = p.root_cause_hint or "(no expected-collision entry)"
        ids = ",".join(p.transcript_ids)
        line = (
            f"{p.true_label:5s}  {p.predicted_label:5s}  {p.count:3d}  "
            f"{expected:5s}  {hint}"
        )
        out.append(line)
        out.append(f"{' ' * 25}↳ {ids}")
    out.append("```")
    return "\n".join(out)


def _render_matrix(rep: ConfusionReport) -> str:
    labels, matrix = matrix_grid(rep)
    if not labels:
        return "_Empty matrix._"
    out = ["```"]
    header = "      " + "  ".join(f"{l:>5s}" for l in labels)
    out.append(header)
    for i, label in enumerate(labels):
        row = f"{label:5s} " + "  ".join(f"{matrix[i][j]:5d}" for j in range(len(labels)))
        out.append(row)
    out.append("```")
    out.append("_Rows = true label (corrected), cols = predicted._")
    return "\n".join(out)


def _section_calibration(r: EvaluationResult) -> str:
    cal = r.calibration_vs_corrected
    out = [_h2("Confidence calibration")]
    out.append(_kv("Expected Calibration Error (ECE)", f"{cal.ece:.3f}"))
    out.append(_kv("Maximum Calibration Error (MCE)", f"{cal.mce:.3f}"))
    out.append(_kv("N samples", cal.n_samples))
    out.append("")
    out.append(_h3("Reliability diagram"))
    out.append("```")
    out.append(
        f"{'BIN':12s}  {'N':3s}  {'MEAN_CONF':9s}  {'ACCURACY':8s}  "
        f"{'GAP':6s}  RELIABILITY"
    )
    out.append("-" * 78)
    for b in cal.bins:
        if b.n == 0:
            continue
        out.append(
            f"[{b.lower:.2f}, {b.upper:.2f})  "
            f"{b.n:3d}  {b.mean_confidence:.3f}      "
            f"{b.accuracy:.3f}     "
            f"{b.gap:+.3f}  {_percent_bar(b.accuracy)} acc / "
            f"{_percent_bar(b.mean_confidence)} conf"
        )
    out.append("```")
    out.append(
        "_Positive gap = accuracy > confidence (under-confident). "
        "Negative gap = confidence > accuracy (over-confident)._"
    )
    return "\n".join(out)


def _section_ambiguity(r: EvaluationResult) -> str:
    ag = r.ambiguity_analytics
    out = [_h2("Ambiguity analytics")]
    out.append(_kv(
        "Transcripts with any ambiguity flag",
        f"{ag.n_with_any_flag} / {ag.n_total} ({_pct(ag.n_with_any_flag / ag.n_total if ag.n_total else 0)})",
    ))
    if ag.counts:
        out.append(_h3("Per-flag counts"))
        out.append("```")
        out.append(f"{'FLAG':36s}  {'COUNT':5s}  {'RATE':6s}")
        out.append("-" * 60)
        for flag, count in ag.counts.items():
            rate = ag.rate[flag]
            out.append(f"{flag:36s}  {count:5d}  {_pct(rate):>6s}")
        out.append("```")
    return "\n".join(out)


def _section_failures(r: EvaluationResult) -> str:
    fr = r.failure_report
    out = [_h2("Failure analysis")]
    out.append(_kv("Total failures (engine ≠ corrected, or disputed disagreement)", fr.n_failures))
    out.append(_kv("Label-noise (engine right, filename wrong)", fr.n_label_noise))
    out.append(_kv("True errors (engine ≠ corrected)", fr.n_true_errors))
    if not fr.clusters:
        out.append("\n_No failures clustered._")
        return "\n".join(out)
    out.append("")
    for cluster in fr.clusters:
        out.append(_h3(f"Cluster: {cluster.category.value}"))
        out.extend(_render_failure_cluster(cluster))
    return "\n".join(out)


def _render_failure_cluster(cluster: FailureCluster) -> List[str]:
    out = []
    for c in cluster.cases:
        true_lbl = c.true_label if c.true_label is not None else "(disputed)"
        out.append(
            f"- **{c.transcript_id}**: predicted={c.predicted_label} "
            f"(conf={c.confidence:.2f}); true={true_lbl}; "
            f"original={c.original_label}"
        )
        out.append(f"    - _Root cause_: {c.root_cause_hint}")
        if c.secondary_categories:
            out.append(
                f"    - _Secondary categories_: "
                + ", ".join(s.value for s in c.secondary_categories)
            )
        if c.ambiguity_flags:
            out.append(
                f"    - _Flags_: "
                + ", ".join(f.value for f in c.ambiguity_flags)
            )
        if c.ontology_suggestions:
            for sug in c.ontology_suggestions:
                out.append(
                    f"    - _Ontology gap_: "
                    f"canonical={sug.canonical!r}; missing="
                    f"{list(sug.missing_surface_forms)}; rationale="
                    f"{sug.rationale}"
                )
    return out


def _section_routing(r: EvaluationResult) -> str:
    s = r.routing_summary
    out = [_h2("Human-review routing")]
    out.append(_kv("Total decisions", s.n_total))
    out.append(_kv(
        "AUTO_APPROVE", f"{s.n_auto_approve} ({_pct(s.auto_approve_pct)})"
    ))
    out.append(_kv(
        "REVIEW", f"{s.n_review} ({_pct(s.review_pct)})"
    ))
    out.append(_kv(
        "REJECT", f"{s.n_reject} ({_pct(s.reject_pct)})"
    ))
    out.append("")
    out.append(_h3("Per-transcript verdicts"))
    out.append("```")
    out.append(f"{'ID':10s}  {'RECOMMENDATION':16s}  REASON")
    out.append("-" * 78)
    for v in s.verdicts:
        out.append(f"{v.transcript_id:10s}  {v.recommendation.value:16s}  {v.reason}")
    out.append("```")
    return "\n".join(out)


def _section_threshold_scan(r: EvaluationResult) -> str:
    out = [_h2("Auto-approve threshold scan")]
    out.append("```")
    out.append(
        f"{'THRESHOLD':9s}  {'AUTO':5s}  {'REVIEW':6s}  {'REJECT':6s}  "
        f"{'AUTO%':6s}  {'REV%':5s}  {'REJ%':5s}"
    )
    out.append("-" * 60)
    for p in r.threshold_scan:
        out.append(
            f"{p.auto_approve_threshold:.2f}      "
            f"{p.n_auto_approve:5d}  {p.n_review:6d}  {p.n_reject:6d}  "
            f"{_pct(p.auto_approve_pct):>6s}  "
            f"{_pct(p.review_pct):>5s}  {_pct(p.reject_pct):>5s}"
        )
    out.append("```")
    out.append(
        "_Use this table to pick a threshold matching your human-review capacity._"
    )
    return "\n".join(out)


def _section_performance(r: EvaluationResult) -> str:
    p = r.performance
    out = [_h2("Performance profile")]
    out.append(_kv("N transcripts", p.n_transcripts))
    out.append(_kv("Total wall time", f"{p.total_elapsed_ms:.1f} ms"))
    out.append(_kv("Mean per transcript", f"{p.mean_elapsed_ms:.2f} ms"))
    out.append(_kv("P50 / P95 / P99", f"{p.p50_elapsed_ms:.2f} / {p.p95_elapsed_ms:.2f} / {p.p99_elapsed_ms:.2f} ms"))
    out.append(_kv("Min / Max", f"{p.min_elapsed_ms:.2f} / {p.max_elapsed_ms:.2f} ms"))
    out.append(_kv("Throughput", f"{p.transcripts_per_second:.1f} transcripts/sec"))
    return "\n".join(out)


def _section_production_readiness(r: EvaluationResult) -> str:
    """A small heuristic-based 'are we ready?' summary.

    These checks are deliberately strict. The exact numbers are
    starter thresholds — the operator tunes them to their risk
    appetite."""
    checks: List[str] = []
    g = r.metrics_vs_corrected
    p = r.performance
    cal = r.calibration_vs_corrected

    def check(name: str, ok: bool, detail: str) -> None:
        marker = "[OK]" if ok else "[FAIL]"
        checks.append(f"- {marker} **{name}** — {detail}")

    check(
        "Headline accuracy ≥ 80%",
        g.accuracy >= 0.80,
        f"got {_pct(g.accuracy)} (corrected labels, n={g.n_samples}).",
    )
    check(
        "Macro F1 ≥ 0.75",
        g.macro_f1 >= 0.75,
        f"got {g.macro_f1:.3f}.",
    )
    check(
        "ECE ≤ 0.15",
        cal.ece <= 0.15,
        f"got {cal.ece:.3f}.",
    )
    check(
        "P95 latency < 50 ms",
        p.p95_elapsed_ms < 50.0,
        f"got {p.p95_elapsed_ms:.2f} ms.",
    )
    check(
        "Throughput ≥ 50 transcripts/sec",
        p.transcripts_per_second >= 50.0,
        f"got {p.transcripts_per_second:.1f} tps.",
    )
    if r.routing_summary.auto_approve_pct + r.routing_summary.review_pct >= 0.5:
        check(
            "Most decisions are AUTO_APPROVE or REVIEW (not REJECT)",
            True,
            f"reject rate = {_pct(r.routing_summary.reject_pct)}.",
        )
    else:
        check(
            "Most decisions are AUTO_APPROVE or REVIEW (not REJECT)",
            False,
            f"reject rate = {_pct(r.routing_summary.reject_pct)} — too many calls have no useful signal.",
        )

    out = [_h2("Production-readiness checks")]
    out.append(
        "_These are starter thresholds. Tune to your operational risk appetite._"
    )
    out.append("")
    out.extend(checks)
    out.append("")
    out.append(
        "**Note:** A gold set of 7 transcripts is too small for "
        "reliable production-readiness signal. The numbers above are "
        "indicative; rerun once a labelled corpus of ≥ 100 transcripts "
        "is available."
    )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# JSON rendering
# ---------------------------------------------------------------------------


def result_to_jsonable(result: EvaluationResult) -> Dict[str, Any]:
    """Convert an ``EvaluationResult`` to a JSON-serialisable dict."""
    return {
        "summary": _summary_dict(result),
        "records": [_record_to_jsonable(r) for r in result.records],
        "global_metrics": {
            "vs_corrected": _global_metrics_dict(result.metrics_vs_corrected),
            "vs_original": _global_metrics_dict(result.metrics_vs_original),
        },
        "per_class_vs_corrected": [_per_class_dict(m) for m in result.per_class_vs_corrected],
        "per_class_vs_original": [_per_class_dict(m) for m in result.per_class_vs_original],
        "ranking_vs_corrected": _ranking_dict(result.ranking_vs_corrected),
        "confidence_correctness": _conf_corr_dict(
            result.confidence_correctness_vs_corrected
        ),
        "confusion_vs_corrected": _confusion_dict(result.confusion_vs_corrected),
        "confusion_vs_original": _confusion_dict(result.confusion_vs_original),
        "calibration_vs_corrected": _calibration_dict(result.calibration_vs_corrected),
        "ambiguity_analytics": _ambiguity_dict(result.ambiguity_analytics),
        "failure_report": _failure_report_dict(result.failure_report),
        "routing_summary": _routing_summary_dict(result.routing_summary),
        "threshold_scan": [_threshold_dict(p) for p in result.threshold_scan],
        "performance": _performance_dict(result.performance),
    }


def _summary_dict(r: EvaluationResult) -> Dict[str, Any]:
    return {
        "n_transcripts": len(r.records),
        "n_label_noise": r.n_label_noise,
        "n_true_errors": r.n_true_errors,
        "n_disputed": r.n_disputed,
        "accuracy_vs_corrected": r.metrics_vs_corrected.accuracy,
        "accuracy_vs_original": r.metrics_vs_original.accuracy,
    }


def _record_to_jsonable(rec: EvaluationRecord) -> Dict[str, Any]:
    return {
        "transcript_id": rec.transcript_id,
        "file_path": rec.file_path,
        "original_label": rec.original_label,
        "corrected_label": rec.corrected_label,
        "predicted_label": rec.predicted_label,
        "predicted_name": rec.predicted_name,
        "confidence": rec.confidence,
        "ranked_candidates": list(rec.ranked_candidates),
        "ambiguity_flag_kinds": list(rec.ambiguity_flag_kinds),
        "agreement": rec.agreement.value,
        "elapsed_ms": rec.elapsed_ms,
        "failure_category": (
            rec.failure_case.category.value if rec.failure_case else None
        ),
    }


def _global_metrics_dict(g: GlobalMetrics) -> Dict[str, Any]:
    return {
        "accuracy": g.accuracy,
        "macro_precision": g.macro_precision,
        "macro_recall": g.macro_recall,
        "macro_f1": g.macro_f1,
        "n_samples": g.n_samples,
        "n_correct": g.n_correct,
    }


def _per_class_dict(m: PerClassMetric) -> Dict[str, Any]:
    return {
        "code": m.code,
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "support": m.support,
        "predicted": m.predicted,
        "true_positives": m.true_positives,
    }


def _ranking_dict(rm: RankingMetrics) -> Dict[str, Any]:
    return {
        "top_1": rm.top_1,
        "top_2": rm.top_2,
        "top_3": rm.top_3,
        "n_samples": rm.n_samples,
    }


def _conf_corr_dict(cc: ConfidenceCorrectness) -> Dict[str, Any]:
    return {
        "n_correct": cc.n_correct,
        "n_incorrect": cc.n_incorrect,
        "mean_confidence_overall": cc.mean_confidence_overall,
        "mean_confidence_correct": cc.mean_confidence_correct,
        "mean_confidence_incorrect": cc.mean_confidence_incorrect,
    }


def _confusion_dict(rep: ConfusionReport) -> Dict[str, Any]:
    return {
        "labels": list(rep.labels),
        "cells": [
            {
                "true_label": c.true_label,
                "predicted_label": c.predicted_label,
                "count": c.count,
                "is_correct": c.is_correct,
            }
            for c in rep.cells
        ],
        "top_pairs": [
            {
                "true_label": p.true_label,
                "predicted_label": p.predicted_label,
                "count": p.count,
                "transcript_ids": list(p.transcript_ids),
                "expected": p.expected,
                "root_cause_hint": p.root_cause_hint,
            }
            for p in rep.top_pairs
        ],
    }


def _calibration_dict(cal: CalibrationReport) -> Dict[str, Any]:
    return {
        "ece": cal.ece,
        "mce": cal.mce,
        "n_samples": cal.n_samples,
        "bins": [
            {
                "lower": b.lower,
                "upper": b.upper,
                "n": b.n,
                "n_correct": b.n_correct,
                "mean_confidence": b.mean_confidence,
                "accuracy": b.accuracy,
                "gap": b.gap,
            }
            for b in cal.bins
        ],
    }


def _ambiguity_dict(ag: AmbiguityAnalytics) -> Dict[str, Any]:
    return {
        "n_with_any_flag": ag.n_with_any_flag,
        "n_total": ag.n_total,
        "counts": dict(ag.counts),
        "rate": dict(ag.rate),
    }


def _failure_report_dict(fr: FailureReport) -> Dict[str, Any]:
    return {
        "n_failures": fr.n_failures,
        "n_label_noise": fr.n_label_noise,
        "n_true_errors": fr.n_true_errors,
        "clusters": [
            {
                "category": cluster.category.value,
                "cases": [_failure_case_dict(c) for c in cluster.cases],
            }
            for cluster in fr.clusters
        ],
    }


def _failure_case_dict(c: FailureCase) -> Dict[str, Any]:
    return {
        "transcript_id": c.transcript_id,
        "true_label": c.true_label,
        "original_label": c.original_label,
        "predicted_label": c.predicted_label,
        "confidence": c.confidence,
        "category": c.category.value,
        "secondary_categories": [s.value for s in c.secondary_categories],
        "root_cause_hint": c.root_cause_hint,
        "ambiguity_flags": [f.value for f in c.ambiguity_flags],
        "ontology_suggestions": [
            {
                "canonical": s.canonical,
                "missing_surface_forms": list(s.missing_surface_forms),
                "rationale": s.rationale,
            }
            for s in c.ontology_suggestions
        ],
    }


def _routing_summary_dict(s: RoutingSummary) -> Dict[str, Any]:
    return {
        "n_total": s.n_total,
        "n_auto_approve": s.n_auto_approve,
        "n_review": s.n_review,
        "n_reject": s.n_reject,
        "auto_approve_pct": s.auto_approve_pct,
        "review_pct": s.review_pct,
        "reject_pct": s.reject_pct,
        "verdicts": [
            {
                "transcript_id": v.transcript_id,
                "recommendation": v.recommendation.value,
                "reason": v.reason,
                "triggered_flags": [f.value for f in v.triggered_flags],
            }
            for v in s.verdicts
        ],
    }


def _threshold_dict(p: ThresholdScanPoint) -> Dict[str, Any]:
    return {
        "auto_approve_threshold": p.auto_approve_threshold,
        "n_auto_approve": p.n_auto_approve,
        "n_review": p.n_review,
        "n_reject": p.n_reject,
        "auto_approve_pct": p.auto_approve_pct,
        "review_pct": p.review_pct,
        "reject_pct": p.reject_pct,
    }


def _performance_dict(p: PerformanceProfile) -> Dict[str, Any]:
    return {
        "n_transcripts": p.n_transcripts,
        "total_elapsed_ms": p.total_elapsed_ms,
        "mean_elapsed_ms": p.mean_elapsed_ms,
        "p50_elapsed_ms": p.p50_elapsed_ms,
        "p95_elapsed_ms": p.p95_elapsed_ms,
        "p99_elapsed_ms": p.p99_elapsed_ms,
        "min_elapsed_ms": p.min_elapsed_ms,
        "max_elapsed_ms": p.max_elapsed_ms,
        "transcripts_per_second": p.transcripts_per_second,
    }


def render_json_report(result: EvaluationResult, *, indent: int = 2) -> str:
    """Convenience wrapper around ``result_to_jsonable``."""
    return json.dumps(
        result_to_jsonable(result),
        ensure_ascii=False,
        indent=indent,
        sort_keys=True,
    )
