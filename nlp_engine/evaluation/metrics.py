"""metrics — pure-function metric primitives for evaluation.

This module is intentionally label-agnostic: it takes paired
``(true_label, predicted_label)`` sequences and returns named tuples
/ dataclasses. The harness picks which label dimension to score
against (``original`` vs ``corrected``) and calls these functions.

Why hand-rolled instead of importing scikit-learn?
--------------------------------------------------
1. We're allergic to heavy dependencies for a 7-transcript starter
   gold set. The full ``sklearn`` import is >2 s on cold start.
2. The metrics are simple enough that a 100-line module is more
   auditable than a black-box import.
3. We need exact control over ``zero-division`` semantics and the
   handling of ``None`` (disputed-label) entries — sklearn's defaults
   don't match our requirements.

All functions are pure: same input → same output, no I/O, no
mutation. The output dataclasses are frozen.

Per-disposition metrics use *macro* averaging because the gold set is
imbalanced and we want each disposition's signal to be equally weighted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerClassMetric:
    """Per-disposition precision / recall / F1 / support."""

    code: str
    precision: float
    recall: float
    f1: float
    support: int   # true positives + false negatives (i.e. true label count)
    predicted: int  # how many times we predicted this class
    true_positives: int


@dataclass(frozen=True)
class GlobalMetrics:
    """Headline accuracy + macro P/R/F1."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    n_samples: int
    n_correct: int


@dataclass(frozen=True)
class RankingMetrics:
    """Top-K accuracy across ranked candidate lists."""

    top_1: float
    top_2: float
    top_3: float
    n_samples: int


@dataclass(frozen=True)
class ConfidenceCorrectness:
    """Average confidence on correct vs incorrect predictions.

    Useful for sanity check: if average-on-incorrect > average-on-
    correct, the model is **anti-calibrated** and confidence carries
    inverted signal."""

    n_correct: int
    n_incorrect: int
    mean_confidence_overall: float
    mean_confidence_correct: float
    mean_confidence_incorrect: float


# ---------------------------------------------------------------------------
# Sanity helpers
# ---------------------------------------------------------------------------


def _filter_unknowns(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
) -> Tuple[List[str], List[str]]:
    """Drop pairs where ``y_true`` is None (disputed labels). We
    NEVER drop based on ``y_pred`` — the engine always emits a
    disposition, so a missing prediction would be a real bug."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) must have "
            "the same length"
        )
    out_t: List[str] = []
    out_p: List[str] = []
    for t, p in zip(y_true, y_pred):
        if t is None:
            continue
        if p is None:
            raise ValueError(
                "predicted label is None — the engine should always emit a "
                "disposition; got None for true label " + repr(t)
            )
        out_t.append(t)
        out_p.append(p)
    return out_t, out_p


# ---------------------------------------------------------------------------
# Global metrics
# ---------------------------------------------------------------------------


def accuracy(
    y_true: Sequence[Optional[str]], y_pred: Sequence[Optional[str]]
) -> float:
    """Headline accuracy. Drops disputed entries (true=None)."""
    t, p = _filter_unknowns(y_true, y_pred)
    if not t:
        return 0.0
    return sum(1 for a, b in zip(t, p) if a == b) / len(t)


def confusion_pairs(
    y_true: Sequence[Optional[str]], y_pred: Sequence[Optional[str]]
) -> Dict[Tuple[str, str], int]:
    """Return a sparse confusion-pair counter: ``(true, pred) → count``.

    Diagonal entries (correct predictions) are included.
    """
    t, p = _filter_unknowns(y_true, y_pred)
    out: Dict[Tuple[str, str], int] = {}
    for a, b in zip(t, p):
        out[(a, b)] = out.get((a, b), 0) + 1
    return out


# ---------------------------------------------------------------------------
# Per-class metrics
# ---------------------------------------------------------------------------


def per_class_metrics(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
    codes: Iterable[str],
) -> Tuple[PerClassMetric, ...]:
    """Compute precision/recall/F1/support per disposition code.

    Codes that have zero true-label support AND zero predictions are
    excluded from the output (no signal to report)."""
    t, p = _filter_unknowns(y_true, y_pred)
    out: List[PerClassMetric] = []
    for code in codes:
        tp = sum(1 for a, b in zip(t, p) if a == code and b == code)
        fp = sum(1 for a, b in zip(t, p) if a != code and b == code)
        fn = sum(1 for a, b in zip(t, p) if a == code and b != code)
        support = tp + fn
        predicted = tp + fp
        if support == 0 and predicted == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        out.append(
            PerClassMetric(
                code=code,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
                predicted=predicted,
                true_positives=tp,
            )
        )
    return tuple(out)


def global_metrics(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
    codes: Iterable[str],
) -> GlobalMetrics:
    """Compute global accuracy + macro P/R/F1.

    Macro averaging treats every disposition equally regardless of
    support count — appropriate for an imbalanced gold set where we
    care about correctness on each disposition class."""
    t, p = _filter_unknowns(y_true, y_pred)
    n = len(t)
    n_correct = sum(1 for a, b in zip(t, p) if a == b)
    pcs = per_class_metrics(t, p, codes)
    if pcs:
        mp = sum(m.precision for m in pcs) / len(pcs)
        mr = sum(m.recall for m in pcs) / len(pcs)
        mf = sum(m.f1 for m in pcs) / len(pcs)
    else:
        mp = mr = mf = 0.0
    return GlobalMetrics(
        accuracy=(n_correct / n) if n else 0.0,
        macro_precision=mp,
        macro_recall=mr,
        macro_f1=mf,
        n_samples=n,
        n_correct=n_correct,
    )


# ---------------------------------------------------------------------------
# Ranking metrics (top-K accuracy)
# ---------------------------------------------------------------------------


def top_k_accuracy(
    y_true: Sequence[Optional[str]],
    y_ranked: Sequence[Sequence[str]],
    k: int,
) -> float:
    """Top-K accuracy: fraction of samples where ``y_true`` appears in
    the first K ranked candidates.

    ``y_ranked[i]`` is the ranked list of candidate codes for the i-th
    sample (winner first, runner-up second, etc.). Disputed entries
    (``y_true=None``) are dropped.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(y_true) != len(y_ranked):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_ranked ({len(y_ranked)}) must have "
            "the same length"
        )
    hits = 0
    total = 0
    for true_label, ranked in zip(y_true, y_ranked):
        if true_label is None:
            continue
        total += 1
        if true_label in ranked[:k]:
            hits += 1
    return (hits / total) if total else 0.0


def ranking_metrics(
    y_true: Sequence[Optional[str]],
    y_ranked: Sequence[Sequence[str]],
) -> RankingMetrics:
    """Compute top-1, top-2, top-3 accuracy."""
    n = sum(1 for t in y_true if t is not None)
    return RankingMetrics(
        top_1=top_k_accuracy(y_true, y_ranked, 1),
        top_2=top_k_accuracy(y_true, y_ranked, 2),
        top_3=top_k_accuracy(y_true, y_ranked, 3),
        n_samples=n,
    )


# ---------------------------------------------------------------------------
# Confidence-vs-correctness
# ---------------------------------------------------------------------------


def confidence_correctness(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
    confidences: Sequence[float],
) -> ConfidenceCorrectness:
    """Compare mean confidence on correct vs incorrect predictions.

    A well-calibrated model should have ``mean_correct > mean_incorrect``
    by a clear margin. If they're roughly equal, confidence carries
    little signal. If ``mean_incorrect > mean_correct``, the model is
    actively misleading and confidence cannot be used for routing."""
    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError(
            "y_true, y_pred, and confidences must all have the same length"
        )
    correct_confs: List[float] = []
    incorrect_confs: List[float] = []
    for t, p, c in zip(y_true, y_pred, confidences):
        if t is None:
            continue
        if t == p:
            correct_confs.append(c)
        else:
            incorrect_confs.append(c)
    all_confs = correct_confs + incorrect_confs
    return ConfidenceCorrectness(
        n_correct=len(correct_confs),
        n_incorrect=len(incorrect_confs),
        mean_confidence_overall=(
            sum(all_confs) / len(all_confs) if all_confs else 0.0
        ),
        mean_confidence_correct=(
            sum(correct_confs) / len(correct_confs) if correct_confs else 0.0
        ),
        mean_confidence_incorrect=(
            sum(incorrect_confs) / len(incorrect_confs)
            if incorrect_confs
            else 0.0
        ),
    )
