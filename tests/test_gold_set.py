"""Tests for nlp_engine.gold_set."""

from __future__ import annotations

import os

from nlp_engine.evaluation.gold_set import (
    GOLD_SET,
    GoldEntry,
    gold_by_id,
    gold_by_path,
    gold_corrected_only,
    gold_disputed,
    gold_label_noise,
)


def test_gold_entries_have_unique_ids() -> None:
    ids = [g.transcript_id for g in GOLD_SET]
    assert len(ids) == len(set(ids))


def test_gold_entries_have_unique_paths() -> None:
    paths = [g.file_path for g in GOLD_SET]
    assert len(paths) == len(set(paths))


def test_gold_entry_paths_exist_on_disk() -> None:
    """All curated file paths must resolve to actual files."""
    for g in GOLD_SET:
        assert os.path.exists(g.file_path), (
            f"Gold-set transcript missing on disk: {g.file_path}"
        )


def test_label_noise_subset_matches_curated_disagreements() -> None:
    """We deliberately curated F21589 and F21731C as label noise."""
    ids = {g.transcript_id for g in gold_label_noise()}
    assert ids == {"F21589", "F21731C"}


def test_disputed_subset_includes_F21785B() -> None:
    ids = {g.transcript_id for g in gold_disputed()}
    assert "F21785B" in ids


def test_corrected_only_excludes_disputed() -> None:
    corrected_ids = {g.transcript_id for g in gold_corrected_only()}
    disputed_ids = {g.transcript_id for g in gold_disputed()}
    assert corrected_ids.isdisjoint(disputed_ids)


def test_gold_by_id_and_by_path_round_trip() -> None:
    by_id = gold_by_id()
    by_path = gold_by_path()
    for g in GOLD_SET:
        assert by_id[g.transcript_id] is g
        assert by_path[g.file_path] is g


def test_gold_entry_is_frozen() -> None:
    """GoldEntry should be immutable for safe consumption by the
    evaluation pipeline."""
    g = GOLD_SET[0]
    import dataclasses

    assert dataclasses.is_dataclass(g)
    try:
        g.transcript_id = "MUTATED"  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("GoldEntry should be frozen")
