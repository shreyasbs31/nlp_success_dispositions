"""Shared pytest fixtures.

The ``drive-download-20260521T084027Z-3-001/`` folder holds the seven
illustrative transcripts that were used during development. They are
not training data — the engine is built to classify arbitrary
unseen transcripts. These fixtures simply make those files available
to tests that exercise the pipeline against real ASR output."""

from __future__ import annotations

import glob
import os

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRANSCRIPT_DIR = os.path.join(REPO_ROOT, "drive-download-20260521T084027Z-3-001")


# Mapping from a stable shortcode to a filename substring. Used purely
# to locate the seven illustrative transcripts during tests.
TRANSCRIPT_SHORTCODES: dict[str, str] = {
    "F21422": "Request For Cheque Pinck Up",
    "F21449": "Assured To Pay To Advisor",
    "F21785B": "Assured To Pay at FG Branch",
    "F21589": "Assured To Pay at Bank",
    "F21785O": "Assured To Pay Via Online",
    "F21731C": "Assuredt To Pay Via Cash Outlets",
    "F21731E": "Assured to pay via SI-ECS",
}


def _resolve_path(shortcode_substring: str) -> str:
    pattern = os.path.join(TRANSCRIPT_DIR, f"*{shortcode_substring}*.txt")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(
            f"no transcript file matched substring {shortcode_substring!r} "
            f"under {TRANSCRIPT_DIR!r}"
        )
    return matches[0]


@pytest.fixture(scope="session")
def transcript_paths() -> dict[str, str]:
    return {code: _resolve_path(sub) for code, sub in TRANSCRIPT_SHORTCODES.items()}


@pytest.fixture(scope="session")
def transcript_dir() -> str:
    return TRANSCRIPT_DIR
