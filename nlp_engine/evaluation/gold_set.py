"""gold_set — labelled corpus for evaluation.

Each gold-set entry carries TWO labels:

  * ``original_label``  — the disposition encoded in the source
    filename. This reflects the call-centre operator's tag and is
    treated as noisy.
  * ``corrected_label`` — the disposition that the transcript content
    actually supports, manually curated from a close reading of the
    transcript. ``None`` means the call is genuinely ambiguous and
    no single disposition is defensible.

The evaluation harness computes metrics against BOTH labels:

  * accuracy-vs-corrected is the headline correctness signal,
  * accuracy-vs-original surfaces label-noise rate,
  * the gap between the two is itself a measurement.

Design note
-----------
This module deliberately ships the small initial gold set inline as
Python. When a larger labelled corpus is available, replace
``GOLD_SET`` with a loader from CSV / JSON / a labelled DB query.
Everything downstream in Phase 5 consumes ``GoldEntry`` objects, so
the loader is the only thing that needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldEntry:
    """One labelled transcript.

    Attributes
    ----------
    transcript_id
        Short stable identifier (e.g. "F21589"). Used for cross-
        referencing in reports.
    file_path
        Relative path under the workspace root.
    original_label
        Disposition code from the filename (4-digit string). May
        disagree with the transcript content.
    corrected_label
        Manually curated disposition the transcript content supports.
        ``None`` means genuinely ambiguous — exclude from strict
        accuracy but include in disagreement / routing analysis.
    label_notes
        Free-text explanation of WHY the corrected label differs from
        the original (or why the call is ambiguous).
    """

    transcript_id: str
    file_path: str
    original_label: str
    corrected_label: Optional[str]
    label_notes: str = ""


# ---------------------------------------------------------------------------
# Curated gold set
# ---------------------------------------------------------------------------
#
# Corrections below are derived from a close reading of each
# transcript (see PHASE_01_ANALYSIS.md for transcript-level notes).
# Each `corrected_label` entry includes an explicit `label_notes`
# explaining the curation decision.

GOLD_SET: Tuple[GoldEntry, ...] = (
    GoldEntry(
        transcript_id="F21589",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_ Assured To Pay at Bank _Persistency_calling_"
            "Persistency_calling_21589.txt"
        ),
        original_label="0024",
        corrected_label="0013",
        label_notes=(
            "Filename suggests Assured (future) at Bank (0024), but "
            "the customer states the payment was already deposited at "
            "their own bank — past tense. Correct disposition is 0013 "
            "(Submitted Via Bank). Phase 1 analysis flagged this."
        ),
    ),
    GoldEntry(
        transcript_id="F21449",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Assured To Pay To Advisor_Persistency_calling_"
            "Persistency_calling_21449_20260411172634.txt"
        ),
        original_label="0022",
        corrected_label="0022",
        label_notes=(
            "Filename and content agree: customer commits to paying "
            "through their advisor in the future."
        ),
    ),
    GoldEntry(
        transcript_id="F21785O",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Assured To Pay Via Online_Persistency_calling_"
            "Persistency_calling_21785_20260410154159.txt"
        ),
        original_label="0025",
        corrected_label="0025",
        label_notes=(
            "Filename and content agree, but this is a PASSIVE online "
            "commitment — the customer affirms an agent-offered link "
            "rather than initiating. Reduced confidence is expected."
        ),
    ),
    GoldEntry(
        transcript_id="F21785B",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Assured To Pay at FG Branch_Persistency_calling_"
            "Persistency_calling_21785_20260413132958.txt"
        ),
        original_label="0023",
        corrected_label=None,
        label_notes=(
            "Disputed. Filename says FG Branch (0023). Customer never "
            "explicitly names a channel — agent sets up online context, "
            "customer says 'we will deposit tonight'. Defensible "
            "readings: 0025 (online, inherited from agent context) OR "
            "0024 (Bank, if 'deposit' is interpreted literally) OR "
            "0023 (FG Branch, if the original tag is trusted). Marked "
            "ambiguous; excluded from strict accuracy but included in "
            "routing/disagreement analysis."
        ),
    ),
    GoldEntry(
        transcript_id="F21731E",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Assured to pay via SI-ECS_Persistency_calling_"
            "Persistency_calling_21731_20260409122700.txt"
        ),
        original_label="0029",
        corrected_label="0029",
        label_notes=(
            "Filename and content agree: customer affirms the SI-ECS "
            "mandate is active and funds are available — a future "
            "auto-debit assurance."
        ),
    ),
    GoldEntry(
        transcript_id="F21731C",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Assuredt To Pay Via Cash Outlets_Persistency_calling_"
            "Persistency_calling_21731_20260407174004.txt"
        ),
        original_label="0026",
        corrected_label="0023",
        label_notes=(
            "Filename says Cash Outlets (0026) but the customer says "
            "they will visit the branch. Correct disposition is 0023 "
            "(Assured to pay at GC Branch). Phase 1 analysis flagged "
            "this as label noise."
        ),
    ),
    GoldEntry(
        transcript_id="F21422",
        file_path=(
            "drive-download-20260521T084027Z-3-001/"
            "Due_Request For Cheque Pinck Up_Persistency_calling_"
            "Persistency_calling_21422_20260401130420.txt"
        ),
        original_label="0021",
        corrected_label="0021",
        label_notes=(
            "Filename and content agree: customer initially mentions "
            "branch deposit, then accepts the pickup offer with "
            "address exchange. 0021 is the correct disposition."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


def gold_by_id() -> Dict[str, GoldEntry]:
    """Convenience: dict keyed by transcript_id."""
    return {entry.transcript_id: entry for entry in GOLD_SET}


def gold_by_path() -> Dict[str, GoldEntry]:
    """Convenience: dict keyed by file_path."""
    return {entry.file_path: entry for entry in GOLD_SET}


def gold_corrected_only() -> Tuple[GoldEntry, ...]:
    """Subset of the gold set where ``corrected_label`` is set."""
    return tuple(e for e in GOLD_SET if e.corrected_label is not None)


def gold_disputed() -> Tuple[GoldEntry, ...]:
    """Subset where ``corrected_label`` is intentionally unset
    (genuinely ambiguous)."""
    return tuple(e for e in GOLD_SET if e.corrected_label is None)


def gold_label_noise() -> Tuple[GoldEntry, ...]:
    """Subset where ``original_label`` and ``corrected_label`` disagree
    AND ``corrected_label`` is set (i.e. confirmed label noise)."""
    return tuple(
        e
        for e in GOLD_SET
        if e.corrected_label is not None
        and e.corrected_label != e.original_label
    )
