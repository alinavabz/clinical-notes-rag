from redact import redact

ALLOWLIST = frozenset({"coumadin", "hematuria", "vicryl"})

FAKE_NOTE = (
    "Patient John Smith was seen on March 3, 2021 at Mercy Hospital in Denver. "
    "He was started on Coumadin today. DIAGNOSIS: Hematuria. "
    "DVT prophylaxis given. Closed with 3-0 Vicryl."
)


def test_identifiers_are_redacted():
    text, counts = redact(FAKE_NOTE, allowlist=ALLOWLIST)
    for identifier in ["John Smith", "March 3, 2021", "Mercy Hospital", "Denver"]:
        assert identifier not in text
    assert "[PERSON]" in text and "[DATE]" in text and "[LOCATION]" in text
    assert sum(counts.values()) >= 4


def test_medical_terms_are_kept():
    text, _ = redact(FAKE_NOTE, allowlist=ALLOWLIST)
    for term in ["Coumadin", "Hematuria", "DVT", "Vicryl", "DIAGNOSIS:", "today"]:
        assert term in text


def test_text_without_entities_is_unchanged():
    note = "the wound was irrigated and closed."
    text, counts = redact(note, allowlist=ALLOWLIST)
    assert text == note
    assert sum(counts.values()) == 0


def test_numeric_dates_are_redacted_but_exam_grades_are_not():
    note = "Transplant in 12/07. PSA from 7/2008. CT on 01/04/07. Murmur 3/6, prostate 2/4, Humulin 70/30."
    text, _ = redact(note, allowlist=ALLOWLIST)
    for date in ["12/07", "7/2008", "01/04/07"]:
        assert date not in text
    for keep in ["3/6", "2/4", "70/30"]:
        assert keep in text


def test_date_redaction_does_not_swallow_neighboring_words():
    text, _ = redact("Seen March 3, 2021. Function decreased, febrile.", allowlist=ALLOWLIST)
    assert text.startswith("Seen [DATE]")
    assert "decreased" in text and "febrile" in text


def test_short_chemical_symbol_does_not_protect_a_name():
    text, _ = redact("The patient's husband, Al, is also present.", allowlist=ALLOWLIST)
    assert "Al," not in text
