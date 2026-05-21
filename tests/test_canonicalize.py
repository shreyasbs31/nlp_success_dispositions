"""Tests for canonicalize — longest-match phrase-to-canonical mapping.

Every test phrase is taken verbatim from the 7 labelled transcripts
(cited in the docstring of the test) or constructed from clearly-
observed lexical patterns.
"""

from __future__ import annotations

from nlp_engine.preprocessing.canonicalize import canonicalize, render_canonical_view


def _canonicals(text: str) -> list[str]:
    return [t.canonical for t in canonicalize(text)]


def _categories(text: str) -> list[str]:
    return [t.category for t in canonicalize(text)]


# ---------------------------------------------------------------------------
# Tense disambiguation — the core Phase 1 problem
# ---------------------------------------------------------------------------


def test_past_perfective_kar_diya() -> None:
    """F21731C: "हर हाल में कल जमा कर दूंगा" -> future.
    Synthetic past variant for tense distinction."""
    assert "DEPOSIT.FUTURE.FIRST_PERSON" in _canonicals("कल जमा कर दूंगा")
    assert "DO.PAST.PERFECTIVE" in _canonicals("payment kar diya")


def test_future_first_person_kar_dunga() -> None:
    """F21731C verbatim phrase fragment."""
    cans = _canonicals("कल जमा कर दूंगा")
    assert "DEPOSIT.FUTURE.FIRST_PERSON" in cans
    assert "TIME.TOMORROW_OR_YESTERDAY" in cans


def test_future_plural_kar_denge() -> None:
    """F21785B: "हम आज शाम को हम जमा कर देंगे" """
    cans = _canonicals("हम आज शाम को हम जमा कर देंगे")
    assert "DEPOSIT.FUTURE.PLURAL" in cans
    assert "TIME.TODAY_EVENING" in cans


def test_advisor_proxy_future_verbs() -> None:
    """F21449: "उसको ही में बुला लूँगा" / "मैं उसको बोल दूंगा" """
    assert "CALL.FUTURE" in _canonicals("मेरा वो एजेंट है उसको ही में बुला लूँगा")
    assert "INSTRUCT.FUTURE" in _canonicals("मैं उसको बोल दूंगा 2 दिन में")


def test_habitual_vs_future_fetch() -> None:
    """F21449: "वो मेरे पास से ले जाता है" (habitual) vs
    "वो मेरे घर पर आकर ले जायेगा" (future). Distinguishable in
    canonical form so Phase 4 can apply the habitual-filter rule."""
    habitual = _canonicals("वो मेरे पास से ले जाता है")
    future = _canonicals("वो मेरे घर पर आकर ले जायेगा")
    assert "FETCH.HABITUAL" in habitual
    assert "FETCH.FUTURE" in future
    assert "FETCH.HABITUAL" not in future
    assert "FETCH.FUTURE" not in habitual


# ---------------------------------------------------------------------------
# Channel / instrument extraction
# ---------------------------------------------------------------------------


def test_bank_channel_and_cheque_instrument() -> None:
    """Customer says they submitted at their own bank by cheque.

    A named bank prefix ("सारस्वत बैंक") canonicalises as BANK_NAME —
    a strictly stronger signal than the bare-channel CHANNEL.BANK_CUSTOMER.
    Phase 4 treats either as evidence of the customer's-bank channel,
    so the test accepts either."""
    text = "सारस्वत बैंक में चेक के माध्यम से सबमिट किया"
    cans = _canonicals(text)
    assert "CHANNEL.BANK_CUSTOMER" in cans or "BANK_NAME" in cans, cans
    assert "INSTRUMENT.CHEQUE" in cans
    assert "SUBMIT.PAST.PERFECTIVE" in cans


def test_unnamed_bank_canonicalises_as_bank_customer() -> None:
    """When the customer says only 'बैंक में' (no named brand), the
    channel canonical must fire."""
    text = "मैं बैंक में जमा कर दूंगा"
    cans = _canonicals(text)
    assert "CHANNEL.BANK_CUSTOMER" in cans
    assert "DEPOSIT.FUTURE.FIRST_PERSON" in cans


def test_branch_channel() -> None:
    """F21422 customer line: 'मैं ब्रांच में जाकर डिपाजिट कर दूंगा'.

    The branch channel and a deposit-future verb must both fire. The
    verb itself can canonicalise to either DEPOSIT.FUTURE.FIRST_PERSON
    (more specific, preferred) or DO.FUTURE.FIRST_PERSON (generic);
    either is acceptable evidence of a deposit-class commitment."""
    text = "मैं ब्रांच में जाकर डिपाजिट कर दूंगा"
    cans = _canonicals(text)
    assert "CHANNEL.BRANCH_GC" in cans
    assert (
        "DEPOSIT.FUTURE.FIRST_PERSON" in cans
        or "DO.FUTURE.FIRST_PERSON" in cans
    ), cans


def test_online_link_channel() -> None:
    """F21785O: agent provides link, customer accepts."""
    text = "लिंक प्रोवाइड कर रही हूँ register मोबाइल नंबर पर"
    cans = _canonicals(text)
    assert "CHANNEL.ONLINE_LINK" in cans


def test_pickup_channel_and_imperative() -> None:
    """F21422: customer accepts pickup with "भेज दीजिये किसी को"."""
    text = "आज की डेट में भेज दीजिये किसी को मैं चेक दे दूंगा"
    cans = _canonicals(text)
    assert "SEND_SOMEONE.IMPERATIVE" in cans
    assert "GIVE.FUTURE" in cans
    assert "INSTRUMENT.CHEQUE" in cans
    assert "TIME.TODAY" in cans


def test_si_ecs_frame_observed_asr() -> None:
    """F21785O ASR variant: 'ऑटो डबल' (= auto debit corrupted)."""
    text = "ऑटो डबल कौन बैंक से होता है"
    cans = _canonicals(text)
    assert "CHANNEL.SI_ECS" in cans


# ---------------------------------------------------------------------------
# Affirm / negate / refusal
# ---------------------------------------------------------------------------


def test_affirm_variants() -> None:
    for phrase in ("हाँ", "जी", "ओके", "ठीक है", "ok", "thik hai"):
        cans = _canonicals(phrase)
        assert cans == ["AFFIRM"], f"{phrase!r} -> {cans}"


def test_negate_variants() -> None:
    for phrase in ("नहीं", "nahi", "nahi nahi"):
        cans = _canonicals(phrase)
        assert "NEGATE" in cans, f"{phrase!r} -> {cans}"


def test_channel_refusal_online() -> None:
    """F21731C verbatim: "मैं ऑनलाइन नहीं चलाता हूँ"."""
    text = "मैं ऑनलाइन नहीं चलाता हूँ"
    cans = _canonicals(text)
    assert "REFUSE_CHANNEL.ONLINE" in cans


# ---------------------------------------------------------------------------
# Longest match priority
# ---------------------------------------------------------------------------


def test_longest_match_kar_diya_beats_constituents() -> None:
    """'kar diya' must be matched as DO.PAST.PERFECTIVE, NOT as
    separate 'kar' + 'diya' tokens."""
    tokens = canonicalize("kar diya")
    assert len(tokens) == 1
    assert tokens[0].canonical == "DO.PAST.PERFECTIVE"


def test_longest_match_jamaa_kar_dunga_beats_kar_dunga() -> None:
    """'jamaa kar dunga' should hit DEPOSIT.FUTURE.FIRST_PERSON,
    NOT just DO.FUTURE.FIRST_PERSON."""
    tokens = canonicalize("jamaa kar dunga")
    assert len(tokens) == 1
    assert tokens[0].canonical == "DEPOSIT.FUTURE.FIRST_PERSON"


# ---------------------------------------------------------------------------
# Word boundary correctness
# ---------------------------------------------------------------------------


def test_word_boundary_prevents_intra_word_match() -> None:
    """'haan' is AFFIRM, but 'haanjee' as one fused word should NOT
    match AFFIRM (the canonicaliser must require boundaries)."""
    # NOTE: 'haan jee' (with space) should still match AFFIRM via 'haan' alone.
    tokens = canonicalize("haanjee")
    # 'haan' inside 'haanjee' has no boundary -> not matched.
    canonicals = [t.canonical for t in tokens]
    assert "AFFIRM" not in canonicals or all(
        t.surface != "haan" for t in tokens
    ), f"unexpected AFFIRM match inside 'haanjee': {tokens}"


def test_offsets_round_trip_to_surface() -> None:
    text = "हाँ कल जमा कर दूंगा"
    for tok in canonicalize(text):
        assert text[tok.start : tok.end] == tok.surface


# ---------------------------------------------------------------------------
# Time tokens
# ---------------------------------------------------------------------------


def test_time_tokens() -> None:
    """F21785O: '24 घंटे की validity'."""
    cans = _canonicals("24 घंटे के अन्दर हो जायेगा")
    assert "TIME.WITHIN_HOURS" in cans
    assert "WILL_HAPPEN.FUTURE" in cans


def test_kal_remains_ambiguous_by_design() -> None:
    """'कल' is direction-ambiguous: it canonicalises to
    TIME.TOMORROW_OR_YESTERDAY regardless of context. Disambiguation
    is a Phase 4 concern based on verb aspect proximity."""
    past_ctx = canonicalize("कल जमा कर दिया")
    future_ctx = canonicalize("कल जमा कर दूंगा")
    assert any(t.canonical == "TIME.TOMORROW_OR_YESTERDAY" for t in past_ctx)
    assert any(t.canonical == "TIME.TOMORROW_OR_YESTERDAY" for t in future_ctx)


# ---------------------------------------------------------------------------
# Render view helper (debug surface)
# ---------------------------------------------------------------------------


def test_render_view_replaces_matched_spans() -> None:
    out = render_canonical_view("हाँ कल जमा कर दूंगा")
    assert "[AFFIRM]" in out
    assert "[TIME.TOMORROW_OR_YESTERDAY]" in out
    assert "[DEPOSIT.FUTURE.FIRST_PERSON]" in out
