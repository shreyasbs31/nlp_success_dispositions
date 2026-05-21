"""regression_runner — baseline snapshot + diff.

Use case: every ontology / rule change should be checkable against
the prior behaviour. This module:

  1. Snapshots a set of decisions to a JSON file (the "baseline").
  2. On a later run, compares the current decisions to the baseline
     and reports:
       * disposition flips (hard regressions),
       * confidence drift (per-transcript delta),
       * flag additions / removals.

The snapshot is intentionally minimal — JSON-serialisable, no
pickle, no embedded Python. Anyone can diff two baselines with `diff`
if they want.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..disposition.disposition_models import FinalDispositionDecision


# ---------------------------------------------------------------------------
# Snapshot schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineEntry:
    """One transcript's baseline."""

    transcript_id: str
    disposition_code: str
    disposition_name: str
    confidence: float
    ambiguity_flags: Tuple[str, ...]   # AmbiguityKind values, sorted
    candidate_codes: Tuple[str, ...]   # ranked, winner first


@dataclass(frozen=True)
class Baseline:
    """A frozen baseline keyed by transcript_id."""

    entries: Tuple[BaselineEntry, ...]
    metadata: Dict[str, str] = None   # type: ignore[assignment]

    def by_id(self) -> Dict[str, BaselineEntry]:
        return {e.transcript_id: e for e in self.entries}


# ---------------------------------------------------------------------------
# Diff schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptDiff:
    """Diff for one transcript."""

    transcript_id: str
    disposition_changed: bool
    baseline_code: Optional[str]
    current_code: Optional[str]
    confidence_baseline: Optional[float]
    confidence_current: Optional[float]
    confidence_delta: Optional[float]
    flags_added: Tuple[str, ...]
    flags_removed: Tuple[str, ...]
    candidate_order_changed: bool


@dataclass(frozen=True)
class RegressionReport:
    """Aggregate diff."""

    diffs: Tuple[TranscriptDiff, ...]
    n_disposition_changes: int
    n_confidence_drifts: int     # |confidence_delta| >= drift_threshold
    n_flag_changes: int          # any flag added or removed
    n_new_transcripts: int       # in current but not in baseline
    n_missing_transcripts: int   # in baseline but not in current
    drift_threshold: float


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def snapshot(
    decisions: Sequence[Tuple[str, FinalDispositionDecision]],
    *,
    metadata: Optional[Dict[str, str]] = None,
) -> Baseline:
    """Build a baseline from a batch of decisions."""
    entries: List[BaselineEntry] = []
    for tid, d in decisions:
        flags = tuple(sorted(f.kind.value for f in d.ambiguity_flags))
        codes = tuple(c.code for c in d.candidates)
        entries.append(
            BaselineEntry(
                transcript_id=tid,
                disposition_code=d.disposition_code,
                disposition_name=d.disposition_name,
                confidence=d.confidence,
                ambiguity_flags=flags,
                candidate_codes=codes,
            )
        )
    return Baseline(
        entries=tuple(entries),
        metadata=dict(metadata) if metadata else {},
    )


def baseline_to_jsonable(baseline: Baseline) -> Dict:
    """Convert a baseline to a JSON-serialisable dict."""
    return {
        "metadata": baseline.metadata or {},
        "entries": [
            {
                "transcript_id": e.transcript_id,
                "disposition_code": e.disposition_code,
                "disposition_name": e.disposition_name,
                "confidence": e.confidence,
                "ambiguity_flags": list(e.ambiguity_flags),
                "candidate_codes": list(e.candidate_codes),
            }
            for e in baseline.entries
        ],
    }


def baseline_from_jsonable(payload: Dict) -> Baseline:
    """Inverse of ``baseline_to_jsonable``."""
    entries = tuple(
        BaselineEntry(
            transcript_id=e["transcript_id"],
            disposition_code=e["disposition_code"],
            disposition_name=e["disposition_name"],
            confidence=float(e["confidence"]),
            ambiguity_flags=tuple(e.get("ambiguity_flags", ())),
            candidate_codes=tuple(e.get("candidate_codes", ())),
        )
        for e in payload.get("entries", [])
    )
    return Baseline(
        entries=entries, metadata=dict(payload.get("metadata", {}))
    )


def diff_baselines(
    baseline: Baseline,
    current: Baseline,
    *,
    drift_threshold: float = 0.05,
) -> RegressionReport:
    """Diff two baselines.

    ``drift_threshold`` controls when a confidence change counts as a
    "drift" — anything below threshold is treated as noise.
    """
    base_by_id = baseline.by_id()
    cur_by_id = current.by_id()

    all_ids = sorted(set(base_by_id) | set(cur_by_id))
    diffs: List[TranscriptDiff] = []
    n_disp = n_conf = n_flag = n_new = n_missing = 0

    for tid in all_ids:
        b = base_by_id.get(tid)
        c = cur_by_id.get(tid)
        if b is None and c is not None:
            n_new += 1
            diffs.append(
                TranscriptDiff(
                    transcript_id=tid,
                    disposition_changed=True,
                    baseline_code=None,
                    current_code=c.disposition_code,
                    confidence_baseline=None,
                    confidence_current=c.confidence,
                    confidence_delta=None,
                    flags_added=tuple(c.ambiguity_flags),
                    flags_removed=(),
                    candidate_order_changed=True,
                )
            )
            continue
        if c is None and b is not None:
            n_missing += 1
            diffs.append(
                TranscriptDiff(
                    transcript_id=tid,
                    disposition_changed=True,
                    baseline_code=b.disposition_code,
                    current_code=None,
                    confidence_baseline=b.confidence,
                    confidence_current=None,
                    confidence_delta=None,
                    flags_added=(),
                    flags_removed=tuple(b.ambiguity_flags),
                    candidate_order_changed=True,
                )
            )
            continue
        assert b is not None and c is not None
        disp_changed = b.disposition_code != c.disposition_code
        conf_delta = c.confidence - b.confidence
        is_drift = abs(conf_delta) >= drift_threshold
        b_flags = set(b.ambiguity_flags)
        c_flags = set(c.ambiguity_flags)
        added = tuple(sorted(c_flags - b_flags))
        removed = tuple(sorted(b_flags - c_flags))
        flag_changed = bool(added or removed)
        order_changed = b.candidate_codes != c.candidate_codes

        if disp_changed:
            n_disp += 1
        if is_drift:
            n_conf += 1
        if flag_changed:
            n_flag += 1

        diffs.append(
            TranscriptDiff(
                transcript_id=tid,
                disposition_changed=disp_changed,
                baseline_code=b.disposition_code,
                current_code=c.disposition_code,
                confidence_baseline=b.confidence,
                confidence_current=c.confidence,
                confidence_delta=conf_delta,
                flags_added=added,
                flags_removed=removed,
                candidate_order_changed=order_changed,
            )
        )

    return RegressionReport(
        diffs=tuple(diffs),
        n_disposition_changes=n_disp,
        n_confidence_drifts=n_conf,
        n_flag_changes=n_flag,
        n_new_transcripts=n_new,
        n_missing_transcripts=n_missing,
        drift_threshold=drift_threshold,
    )


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------


def write_baseline(baseline: Baseline, path: str) -> None:
    """Write the baseline to a JSON file."""
    import json

    payload = baseline_to_jsonable(baseline)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)


def read_baseline(path: str) -> Baseline:
    """Read a baseline from a JSON file."""
    import json

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return baseline_from_jsonable(payload)
