"""calibration — confidence reliability analysis.

The engine emits a confidence in ``[0.10, 0.99]``. Phase 5 needs to
answer: *do high-confidence predictions actually get it right more
often than low-confidence ones?*

We answer this by:

  1. Binning predictions into equal-width confidence buckets.
  2. For each bucket, computing empirical accuracy.
  3. Comparing the bucket's mean confidence to its accuracy.
  4. Summarising the gap as Expected Calibration Error (ECE) and
     Maximum Calibration Error (MCE).

We deliberately do NOT use scikit-learn / matplotlib here — the
numeric outputs are sufficient and a small ASCII reliability bar is
rendered in the reports module.

What "well-calibrated" looks like
---------------------------------
For a well-calibrated model, in a bucket with mean confidence 0.80,
empirical accuracy is ≈ 0.80. Deviations are signed:

  * ``accuracy < confidence``  → over-confident (dangerous; routes
    too few to humans).
  * ``accuracy > confidence``  → under-confident (safe but wastes
    human-review budget).

A small starter gold set will produce noisy estimates. The framework
is what matters; the operator re-runs as more labels arrive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceBin:
    """One bin of the reliability diagram."""

    lower: float           # bin lower bound (inclusive)
    upper: float           # bin upper bound (exclusive, except the last bin)
    n: int                 # count of predictions falling in this bin
    n_correct: int
    mean_confidence: float # average confidence among predictions in bin
    accuracy: float        # n_correct / n  (0.0 if n == 0)
    gap: float             # accuracy - mean_confidence  (signed)


@dataclass(frozen=True)
class CalibrationReport:
    """Reliability diagram + headline numbers.

    ``ece`` is the support-weighted mean absolute gap across bins.
    ``mce`` is the maximum absolute gap.
    """

    bins: Tuple[ConfidenceBin, ...]
    ece: float
    mce: float
    n_samples: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_reliability_bins(
    correctness: Sequence[bool],
    confidences: Sequence[float],
    *,
    n_bins: int = 10,
) -> Tuple[ConfidenceBin, ...]:
    """Partition predictions into equal-width confidence bins."""
    if len(correctness) != len(confidences):
        raise ValueError("correctness and confidences must be same length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if not (0.0 <= min(confidences, default=0.0) <= max(confidences, default=0.0) <= 1.0):
        # Tolerate the engine's clamp ([0.10, 0.99]) — but reject
        # nonsense values that fall outside [0, 1].
        for c in confidences:
            if c < 0.0 or c > 1.0:
                raise ValueError(
                    f"confidence {c!r} outside [0, 1]"
                )

    width = 1.0 / n_bins
    bin_correct = [0] * n_bins
    bin_count = [0] * n_bins
    bin_conf_sum = [0.0] * n_bins
    for c, ok in zip(confidences, correctness):
        # The last bin is closed on the right (so c=1.0 lands in bin n-1).
        idx = min(int(c / width), n_bins - 1)
        bin_count[idx] += 1
        bin_conf_sum[idx] += c
        if ok:
            bin_correct[idx] += 1

    bins: List[ConfidenceBin] = []
    for i in range(n_bins):
        lower = i * width
        upper = (i + 1) * width if i < n_bins - 1 else 1.0
        n = bin_count[i]
        n_correct = bin_correct[i]
        mean_conf = (bin_conf_sum[i] / n) if n else 0.0
        acc = (n_correct / n) if n else 0.0
        gap = acc - mean_conf if n else 0.0
        bins.append(
            ConfidenceBin(
                lower=lower,
                upper=upper,
                n=n,
                n_correct=n_correct,
                mean_confidence=mean_conf,
                accuracy=acc,
                gap=gap,
            )
        )
    return tuple(bins)


def expected_calibration_error(bins: Sequence[ConfidenceBin]) -> float:
    """ECE = support-weighted mean of |accuracy - mean_confidence|.

    Buckets with n=0 contribute nothing.
    """
    total = sum(b.n for b in bins)
    if total == 0:
        return 0.0
    return sum(b.n * abs(b.gap) for b in bins) / total


def maximum_calibration_error(bins: Sequence[ConfidenceBin]) -> float:
    """MCE = max |accuracy - mean_confidence| across non-empty bins.

    A high MCE in a populated bin is a calibration red flag even when
    overall ECE is acceptable.
    """
    nonempty = [b for b in bins if b.n > 0]
    if not nonempty:
        return 0.0
    return max(abs(b.gap) for b in nonempty)


def build_calibration_report(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
    confidences: Sequence[float],
    *,
    n_bins: int = 10,
) -> CalibrationReport:
    """Run the full calibration analysis.

    Disputed entries (``y_true is None``) are dropped — calibration
    needs a ground-truth signal."""
    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError(
            "y_true, y_pred, confidences must all have the same length"
        )
    keep_correct: List[bool] = []
    keep_conf: List[float] = []
    for t, p, c in zip(y_true, y_pred, confidences):
        if t is None:
            continue
        keep_correct.append(t == p)
        keep_conf.append(c)

    bins = build_reliability_bins(keep_correct, keep_conf, n_bins=n_bins)
    return CalibrationReport(
        bins=bins,
        ece=expected_calibration_error(bins),
        mce=maximum_calibration_error(bins),
        n_samples=len(keep_correct),
    )


# ---------------------------------------------------------------------------
# Histogram (orthogonal view: distribution of confidences regardless of
# correctness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceHistogramBin:
    lower: float
    upper: float
    n: int


def confidence_histogram(
    confidences: Sequence[float], *, n_bins: int = 10
) -> Tuple[ConfidenceHistogramBin, ...]:
    """Plain histogram of confidence values (no correctness signal).

    Useful to spot, e.g. "60% of all predictions land in [0.85, 0.99]"
    — a strong signal that the engine is confident by default and that
    the calibration / routing thresholds need to be tighter."""
    width = 1.0 / n_bins
    counts = [0] * n_bins
    for c in confidences:
        idx = min(int(c / width), n_bins - 1)
        counts[idx] += 1
    out: List[ConfidenceHistogramBin] = []
    for i in range(n_bins):
        lower = i * width
        upper = (i + 1) * width if i < n_bins - 1 else 1.0
        out.append(
            ConfidenceHistogramBin(lower=lower, upper=upper, n=counts[i])
        )
    return tuple(out)
