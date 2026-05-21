"""confusion_analysis — confusion matrix, top pairs, and root-cause hints.

This builds on top of ``metrics.py``. The goal isn't a pretty heatmap
— it's to answer:

  * Which TWO dispositions does the engine most often confuse?
  * For each confusion pair, what's the LIKELY root cause?

The root-cause inference is best-effort: it uses the ambiguity flags
already attached to the engine's decisions, the catalogue of expected
collision pairs (e.g. 0014 ↔ 0025), and the gold-set notes column.

We intentionally don't try to be clever here. The output is a small
``ConfusionReport`` that the evaluation reports module renders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Expected collision pairs and their semantic explanations
# ---------------------------------------------------------------------------
#
# The pairs below are the ones flagged in the design brief as
# semantically adjacent. Each entry has a one-line explanation so the
# report can give an operator a head-start on debugging.
#
# Direction-insensitive (we use frozenset as the key).

_EXPECTED_PAIRS: Dict[FrozenSet[str], str] = {
    frozenset({"0014", "0025"}): (
        "Submitted Online vs Assured Online — distinguished only by "
        "tense (past 'kar diya' vs future 'kar dunga'). ASR or "
        "aspect-marker loss flips the call."
    ),
    frozenset({"0013", "0024"}): (
        "Submitted at Bank vs Assured at Bank — same channel, tense "
        "ambiguity (e.g. perfective vs imperfective Hindi forms)."
    ),
    frozenset({"0011", "0016"}): (
        "Submitted To Advisor vs Submitted To GCLI Rep — distinct "
        "actors but ASR commonly mis-attributes which person the "
        "customer named."
    ),
    frozenset({"0021", "0023"}): (
        "Pickup vs Branch — customer often mentions branch BEFORE "
        "accepting pickup; engine's PICKUP_ACCEPT dominance policy "
        "is the main mitigation."
    ),
    frozenset({"0018", "0029"}): (
        "SI-ECS past vs SI-ECS future — distinguished by whether the "
        "current cycle's deduction already happened or is upcoming."
    ),
    frozenset({"0015", "0026"}): (
        "Submitted Cash Outlet vs Assured Cash Outlet — same channel, "
        "tense ambiguity around 'kar diya / kar dunga'."
    ),
    frozenset({"0022", "0011"}): (
        "Assured To Advisor vs Submitted To Advisor — tense pair on "
        "the advisor channel."
    ),
    frozenset({"0014", "0017"}): (
        "Submitted Online vs Other Touchpoints — 0017 is the catch-all "
        "for evidence-poor calls; collision here usually means the "
        "engine fell back to 0017."
    ),
}


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfusionCell:
    """One ``(true, pred, count)`` triple from the matrix."""

    true_label: str
    predicted_label: str
    count: int

    @property
    def is_correct(self) -> bool:
        return self.true_label == self.predicted_label


@dataclass(frozen=True)
class ConfusionPair:
    """An off-diagonal confusion pair (true ≠ pred), with optional
    root-cause hint and the transcript IDs that exhibit it."""

    true_label: str
    predicted_label: str
    count: int
    transcript_ids: Tuple[str, ...]
    expected: bool   # True if this pair is in the curated _EXPECTED_PAIRS
    root_cause_hint: Optional[str]


@dataclass(frozen=True)
class ConfusionReport:
    """The full confusion report: matrix cells + ranked confusion pairs."""

    cells: Tuple[ConfusionCell, ...]
    top_pairs: Tuple[ConfusionPair, ...]   # off-diagonal, sorted by count desc
    labels: Tuple[str, ...]                # union of true + predicted labels


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_confusion_report(
    y_true: Sequence[Optional[str]],
    y_pred: Sequence[Optional[str]],
    transcript_ids: Sequence[str],
    *,
    top_n: int = 10,
) -> ConfusionReport:
    """Build a complete confusion report.

    Parameters
    ----------
    y_true, y_pred
        Paired sequences. Entries with ``y_true is None`` (disputed
        labels) are excluded from the matrix.
    transcript_ids
        Same-length sequence of transcript IDs so the report can name
        the exhibiting calls per confusion pair.
    top_n
        Cap on how many off-diagonal pairs are surfaced in
        ``top_pairs``. Defaults to 10 — usually more than enough for
        the small gold set.
    """
    if not (len(y_true) == len(y_pred) == len(transcript_ids)):
        raise ValueError(
            "y_true, y_pred, transcript_ids must all have the same length"
        )

    cell_counts: Dict[Tuple[str, str], int] = {}
    pair_ids: Dict[Tuple[str, str], List[str]] = {}
    label_set = set()

    for t, p, tid in zip(y_true, y_pred, transcript_ids):
        if t is None:
            continue
        if p is None:
            raise ValueError(f"predicted is None for transcript {tid!r}")
        key = (t, p)
        cell_counts[key] = cell_counts.get(key, 0) + 1
        pair_ids.setdefault(key, []).append(tid)
        label_set.add(t)
        label_set.add(p)

    cells = tuple(
        ConfusionCell(true_label=t, predicted_label=p, count=c)
        for (t, p), c in sorted(cell_counts.items())
    )

    off_diag = [c for c in cells if not c.is_correct]
    off_diag.sort(key=lambda c: (-c.count, c.true_label, c.predicted_label))
    top_pairs: List[ConfusionPair] = []
    for c in off_diag[:top_n]:
        key = (c.true_label, c.predicted_label)
        pair_key = frozenset({c.true_label, c.predicted_label})
        top_pairs.append(
            ConfusionPair(
                true_label=c.true_label,
                predicted_label=c.predicted_label,
                count=c.count,
                transcript_ids=tuple(pair_ids[key]),
                expected=pair_key in _EXPECTED_PAIRS,
                root_cause_hint=_EXPECTED_PAIRS.get(pair_key),
            )
        )

    return ConfusionReport(
        cells=cells,
        top_pairs=tuple(top_pairs),
        labels=tuple(sorted(label_set)),
    )


# ---------------------------------------------------------------------------
# Matrix rendering helpers (text-based, for report layer)
# ---------------------------------------------------------------------------


def matrix_grid(
    report: ConfusionReport,
) -> Tuple[Tuple[str, ...], Tuple[Tuple[int, ...], ...]]:
    """Return ``(labels, matrix)`` for grid rendering.

    ``matrix[i][j]`` is the count where true=labels[i] and pred=labels[j].
    """
    labels = report.labels
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    matrix = [[0] * n for _ in range(n)]
    for cell in report.cells:
        i = idx[cell.true_label]
        j = idx[cell.predicted_label]
        matrix[i][j] = cell.count
    return labels, tuple(tuple(row) for row in matrix)


def known_collision_pairs() -> Tuple[Tuple[str, str, str], ...]:
    """Return the curated ``(code_a, code_b, hint)`` triples. Used by
    the report module to surface "expected" pairs even if they don't
    appear in this run's data — useful for documentation."""
    out: List[Tuple[str, str, str]] = []
    for pair, hint in _EXPECTED_PAIRS.items():
        a, b = sorted(pair)
        out.append((a, b, hint))
    return tuple(sorted(out))
