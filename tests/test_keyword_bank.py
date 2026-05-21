"""Tests for keyword_bank — data integrity.

These tests guard the invariants that make the lexicon trustworthy:
  * No empty variants / canonical names
  * Canonical names follow the dotted convention where applicable
  * No duplicate (variant, canonical) pairs (the canonicaliser
    deduplicates anyway, but duplicates in data signal sloppiness)
  * Every disposition family has lexical coverage
"""

from __future__ import annotations

from collections import Counter

from nlp_engine.preprocessing.keyword_bank import (
    AGENT_ANCHORS,
    BOILERPLATE_ANCHORS,
    IDENTIFIER_ANCHORS,
    LEXICON,
    KeywordEntry,
    all_canonicals,
    entries_for_category,
)


# ---------------------------------------------------------------------------
# Structural invariants
# ---------------------------------------------------------------------------


def test_no_empty_variants() -> None:
    for entry in LEXICON:
        assert entry.variants, f"{entry.canonical} has no variants"
        for v in entry.variants:
            assert v.strip() != "", f"{entry.canonical} has an empty variant"


def test_no_empty_canonical_names() -> None:
    for entry in LEXICON:
        assert entry.canonical.strip() != "", "lexicon entry with empty canonical"


def test_keyword_entry_has_no_provenance_fields() -> None:
    """We deliberately removed inferred/evidence; ensure they cannot creep back."""
    field_names = {f.name for f in KeywordEntry.__dataclass_fields__.values()}
    assert "inferred" not in field_names, "inferred field must not return"
    assert "evidence" not in field_names, "evidence field must not return"


def test_payment_verb_canonical_dotted() -> None:
    """Payment verbs must use dotted canonical names so downstream rule
    code can pattern-match on suffixes (e.g. '.PAST.PERFECTIVE')."""
    for entry in LEXICON:
        if entry.category.startswith("VERB.PAYMENT"):
            assert "." in entry.canonical, (
                f"payment verb {entry.canonical!r} lacks dotted name"
            )


def test_channel_canonical_prefix() -> None:
    """Every channel entry must use the CHANNEL.* canonical prefix."""
    for entry in entries_for_category("CHANNEL"):
        assert entry.canonical.startswith("CHANNEL."), entry.canonical


def test_no_duplicate_variant_canonical_pairs() -> None:
    """Same (variant, canonical) pair should appear only once."""
    seen: set[tuple[str, str]] = set()
    for entry in LEXICON:
        for v in entry.variants:
            key = (v.lower().strip(), entry.canonical)
            assert key not in seen, f"duplicate variant/canonical: {key}"
            seen.add(key)


def test_agent_anchors_present() -> None:
    assert len(AGENT_ANCHORS) >= 30
    assert any("रिकॉर्ड" in a or "recorded" in a.lower() for a in AGENT_ANCHORS)
    assert any("एम्प्लोई" in a or "employee" in a.lower() for a in AGENT_ANCHORS)


def test_boilerplate_anchors_cover_known_blocks() -> None:
    reasons = {ba.reason for ba in BOILERPLATE_ANCHORS}
    for required in (
        "DISCLAIMER_RECORDING",
        "SURVEY_PITCH",
        "CONTACT_INFO",
        "APP_PROMO",
        "CLOSING",
        "AGENT_INTRO",
        "POLICY_PRODUCT",
    ):
        assert required in reasons, f"missing boilerplate reason {required!r}"


def test_identifier_anchors_window_is_bounded() -> None:
    for ia in IDENTIFIER_ANCHORS:
        assert 60 <= ia.max_chars_after_anchor <= 250, (
            f"identifier anchor {ia.anchor!r} has an out-of-range window"
        )


# ---------------------------------------------------------------------------
# Coverage tests — each disposition family must have lexicon support
# ---------------------------------------------------------------------------


def _has_canonical(*names: str) -> bool:
    catalogue = set(all_canonicals())
    return all(n in catalogue for n in names)


def test_submitted_family_has_past_verb_coverage() -> None:
    """0011-0018 Submitted family depends on past-tense verb detection."""
    past_entries = [
        e for e in LEXICON if e.category == "VERB.PAYMENT.PAST"
    ]
    canonicals = {e.canonical for e in past_entries}
    assert "DO.PAST.PERFECTIVE" in canonicals
    assert "DO.PRESENT_PERFECT" in canonicals
    assert "GIVE.PAST.PERFECTIVE" in canonicals
    assert "DEPOSIT.PAST.PERFECTIVE" in canonicals
    assert "SUBMIT.PAST.PERFECTIVE" in canonicals
    assert "PAID.PAST.PERFECTIVE" in canonicals
    assert "DEDUCTED.PAST.PERFECTIVE" in canonicals
    assert "FILL.PAST.PERFECTIVE" in canonicals


def test_assured_family_has_future_verb_coverage() -> None:
    """0021-0029 Assured family depends on future-tense verb detection."""
    future_entries = [
        e for e in LEXICON if e.category == "VERB.PAYMENT.FUTURE"
    ]
    canonicals = {e.canonical for e in future_entries}
    assert "DO.FUTURE.FIRST_PERSON" in canonicals
    assert "DEPOSIT.FUTURE.FIRST_PERSON" in canonicals
    assert "SUBMIT.FUTURE" in canonicals
    assert "PAID.FUTURE" in canonicals
    assert "DEDUCT.FUTURE" in canonicals


def test_every_disposition_family_has_channel_coverage() -> None:
    """One CHANNEL.* canonical must exist per disposition target channel."""
    catalogue = set(all_canonicals())
    # 0011/0022   advisor
    assert "CHANNEL.ADVISOR_OWN" in catalogue
    # 0012/0025   online (link / generic suffices)
    assert "CHANNEL.ONLINE_LINK" in catalogue
    assert "CHANNEL.ONLINE_UPI" in catalogue
    assert "CHANNEL.ONLINE_APP" in catalogue
    # 0013/0026   GCLI branch
    assert "CHANNEL.BRANCH_GC" in catalogue
    # 0014/0027   customer's own bank
    assert "CHANNEL.BANK_CUSTOMER" in catalogue
    # 0015/0028   cash outlet
    assert "CHANNEL.CASH_OUTLET" in catalogue
    # 0016/0021   company rep / pickup
    assert "CHANNEL.GCLI_REP_OTHER" in catalogue
    assert "CHANNEL.PICKUP" in catalogue
    # 0017       other touchpoint (bancassurance/POSP/broker)
    assert "CHANNEL.OTHER_TOUCHPOINT" in catalogue
    # 0018/0029   SI-ECS
    assert "CHANNEL.SI_ECS" in catalogue


def test_instrument_coverage_is_complete() -> None:
    catalogue = set(all_canonicals())
    for c in (
        "INSTRUMENT.CHEQUE",
        "INSTRUMENT.CASH",
        "INSTRUMENT.BANK_TRANSFER",
        "INSTRUMENT.AUTO_DEBIT",
        "INSTRUMENT.LINK_GATEWAY",
        "INSTRUMENT.CARD",
    ):
        assert c in catalogue, f"missing {c!r}"


def test_refusals_have_per_channel_coverage() -> None:
    """For every customer-facing channel we should be able to detect an
    explicit refusal of that channel."""
    refuse_canonicals = {e.canonical for e in entries_for_category("REFUSE_CHANNEL")}
    for c in (
        "REFUSE_CHANNEL.ONLINE",
        "REFUSE_CHANNEL.APP",
        "REFUSE_CHANNEL.UPI",
        "REFUSE_CHANNEL.CARD",
        "REFUSE_CHANNEL.BANK",
        "REFUSE_CHANNEL.BRANCH",
        "REFUSE_CHANNEL.PICKUP",
        "REFUSE_CHANNEL.SI_ECS",
        "REFUSE_CHANNEL.CASH",
        "REFUSE_CHANNEL.CHEQUE",
    ):
        assert c in refuse_canonicals, f"missing {c!r}"


def test_time_references_cover_critical_axes() -> None:
    catalogue = set(all_canonicals())
    for c in (
        "TIME.NOW",
        "TIME.TODAY",
        "TIME.TOMORROW_OR_YESTERDAY",
        "TIME.WITHIN_HOURS",
        "TIME.WITHIN_DAYS",
        "TIME.DUE_DATE",
    ):
        assert c in catalogue, f"missing {c!r}"


def test_bank_names_present_and_separated_from_channel() -> None:
    """BANK_NAME is its own category — Phase 4 uses it as a proximity
    disambiguator for 'branch' ambiguity, separate from CHANNEL.BANK_CUSTOMER."""
    bank_name_entries = entries_for_category("BANK_NAME")
    assert len(bank_name_entries) >= 1
    canonicals = {e.canonical for e in bank_name_entries}
    assert "BANK_NAME" in canonicals
    # A handful of commonly-mentioned banks should appear as variants.
    bank_variants = {v.lower() for e in bank_name_entries for v in e.variants}
    for needle in ("sbi", "hdfc", "icici", "axis", "saraswat"):
        assert any(needle in v for v in bank_variants), needle


def test_advisor_possessive_category_exists() -> None:
    canonicals = {e.canonical for e in entries_for_category("ADVISOR_POSSESSIVE")}
    assert "ADVISOR_POSSESSIVE" in canonicals


def test_si_ecs_frames_cover_active_fund_bounce_mandate() -> None:
    canonicals = {e.canonical for e in entries_for_category("SI_ECS_FRAME")}
    for c in (
        "SI_ECS.ACTIVE",
        "SI_ECS.FUND_AVAILABLE",
        "SI_ECS.BOUNCING_CHARGE",
        "SI_ECS.MANDATE",
    ):
        assert c in canonicals, f"missing {c!r}"


def test_intensity_modifiers_have_both_directions() -> None:
    canonicals = {e.canonical for e in entries_for_category("INTENSITY")}
    assert "INTENSITY.STRONG" in canonicals
    assert "INTENSITY.WEAK" in canonicals


def test_variants_are_unique_within_an_entry() -> None:
    """Catch dictionary-style duplication within a single entry."""
    for entry in LEXICON:
        c = Counter(v.lower().strip() for v in entry.variants)
        for variant, count in c.items():
            assert count == 1, (
                f"{entry.canonical!r} repeats variant {variant!r} {count} times"
            )
