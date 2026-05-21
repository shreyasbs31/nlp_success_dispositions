"""Tests for boilerplate — disclaimer / survey / identifier stripping.

Each test uses a real transcript span (cited inline) so behaviour
is grounded in observed data, not synthetic strings.
"""

from __future__ import annotations

from nlp_engine.preprocessing.boilerplate import (
    RemovedSpan,
    detect_boilerplate,
    strip_boilerplate,
)


def test_recording_disclaimer_is_removed() -> None:
    # Span from F21449 turn 2: agent's intro+disclaimer line.
    text = "ये कॉल रिकॉर्ड किया जा रहा है इंटरनल ट्रेनिंग और क्वालिटी परपज के लिए."
    cleaned, removed = strip_boilerplate(text)
    assert any(s.reason == "DISCLAIMER_RECORDING" for s in removed), removed
    # The disclaimer phrase must not survive in cleaned.
    assert "इंटरनल ट्रेनिंग" not in cleaned
    assert "क्वालिटी परपज" not in cleaned


def test_survey_pitch_extends_to_end_of_turn() -> None:
    # Pattern from F21785B closing turn.
    text = (
        "ठीक है सर हमारे सर्वे पार्टनर मडालिया की तरफ से 1 लिंक आएगी "
        "जीरो से 10 स्केल पर रेट कीजिये"
    )
    cleaned, removed = strip_boilerplate(text)
    reasons = {s.reason for s in removed}
    assert "SURVEY_PITCH" in reasons
    # The whole survey pitch starting at "सर्वे पार्टनर" should be gone.
    assert "सर्वे" not in cleaned
    assert "10 स्केल" not in cleaned
    # The benign opening "ठीक है सर" must survive.
    assert "ठीक है सर" in cleaned


def test_employee_id_window_strips_following_digits() -> None:
    # Pattern from F21785O turn 1.
    text = "आगे बढ़ने से पहले बता रहा हूँ मेरा एम्प्लोई आईडी टू ऑन सेवन फाइफ है."
    cleaned, removed = strip_boilerplate(text)
    assert any(s.reason == "EMPLOYEE_ID" for s in removed)
    assert "टू ऑन सेवन फाइफ" not in cleaned


def test_customer_content_survives_alongside_boilerplate() -> None:
    """Critical: the AGENT_INTRO span must NOT eat adjacent customer-style
    semantic content. Tested with a mixed line where the agent reads the
    company intro right before the customer's commitment phrase."""
    text = (
        "मैं जनराली इंडिया लाइफ इंशोरेंस कंपनी लिमिटेड की तरफ से बात कर रहा हूँ. "
        "हाँ कल जमा कर दूंगा."
    )
    cleaned, removed = strip_boilerplate(text)
    # The agent-intro sentence is boilerplate.
    assert any(s.reason == "AGENT_INTRO" for s in removed)
    # The customer commitment must survive.
    assert "कल जमा कर दूंगा" in cleaned


def test_contact_info_dump_extends_to_end_of_turn() -> None:
    text = (
        "अच्छा. हमारा टोल फ्री नंबर है ऑन ए डबल जीरो वन जीरो डबल टू थ्री डबल फाइव "
        "और व्हाट्सएप नंबर वन जीरो एट."
    )
    cleaned, removed = strip_boilerplate(text)
    reasons = {s.reason for s in removed}
    assert "CONTACT_INFO" in reasons
    assert "टोल फ्री नंबर" not in cleaned
    assert "व्हाट्सएप" not in cleaned
    assert "अच्छा" in cleaned


def test_app_promo_is_removed() -> None:
    text = "हमारा एप play store पर डाउनलोड कर सकते हैं"
    _, removed = strip_boilerplate(text)
    assert any(s.reason == "APP_PROMO" for s in removed)


def test_overlapping_anchors_are_merged() -> None:
    """If two overlapping anchors both fire on the same sentence, the
    output must contain a single merged span, not two."""
    text = (
        "रिकॉर्ड किया जा रहा है इंटरनल ट्रेनिंग और क्वालिटी परपज के लिए."
    )
    removed = detect_boilerplate(text)
    # All three anchors live within the same sentence; expect exactly one span.
    assert len(removed) == 1
    span = removed[0]
    assert all(token in span.reason for token in ("DISCLAIMER_RECORDING",))


def test_empty_text_is_safe() -> None:
    cleaned, removed = strip_boilerplate("")
    assert cleaned == ""
    assert removed == []


def test_offsets_are_into_raw_text() -> None:
    text = "ABC इंटरनल ट्रेनिंग XYZ."
    removed = detect_boilerplate(text)
    assert removed
    span = removed[0]
    assert text[span.start : span.end] == span.text
