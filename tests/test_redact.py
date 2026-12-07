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
