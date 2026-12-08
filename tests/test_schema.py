import pytest
from pydantic import ValidationError

from extract import rule_extract
from schema import Extraction


def test_valid_extraction():
    e = Extraction(diagnosis="Lumbar strain", procedure=None, medications=["Ibuprofen"], body_part="back")
    assert e.diagnosis == "Lumbar strain" and e.medications == ["Ibuprofen"]


def test_empty_like_values_become_none():
    e = Extraction(diagnosis="  None. ", procedure="N/A", body_part="")
    assert e.diagnosis is None and e.procedure is None and e.body_part is None


def test_medications_string_is_split_and_deduplicated():
    e = Extraction(medications="1. Lisinopril 10 mg. 2. Aspirin, aspirin; Lasix and Coumadin")
    assert e.medications == ["Lisinopril 10 mg", "Aspirin", "aspirin", "Lasix", "Coumadin"]


def test_medications_none_becomes_empty_list():
    assert Extraction(medications=None).medications == []


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Extraction(diagnosis="x", allergies="penicillin")


def test_wrong_type_is_rejected():
    with pytest.raises(ValidationError):
        Extraction(medications=[{"name": "Aspirin"}])


def test_long_text_is_truncated():
    assert len(Extraction(diagnosis="a" * 1000).diagnosis) == 300


def test_rules_prefer_postoperative_diagnosis():
    note = ("PREOPERATIVE DIAGNOSIS: Right inguinal hernia. POSTOPERATIVE DIAGNOSIS: Right "
            "incarcerated inguinal hernia. PROCEDURE: Right inguinal hernia repair. FINDINGS: Normal.")
    found = rule_extract(note)
    assert found["diagnosis"].startswith("Right incarcerated inguinal hernia")
    assert found["procedure"].startswith("Right inguinal hernia repair")
    assert found["body_part"] == "groin"


def test_rules_fall_back_when_postoperative_says_same():
    found = rule_extract("PREOPERATIVE DIAGNOSIS: Cholelithiasis. POSTOPERATIVE DIAGNOSIS: Same. "
                         "PROCEDURE: Laparoscopic cholecystectomy.")
    assert found["diagnosis"] == "Cholelithiasis."
    assert found["body_part"] == "gallbladder"


def test_rules_skip_prose_and_redacted_medications():
    found = rule_extract("MEDICATIONS: [PERSON] and [ORGANIZATION]. IMPRESSION: I have explained "
                         "the risks to him. ASSESSMENT: Morbid obesity.")
    assert found["diagnosis"] == "Morbid obesity."
    assert "medications" not in found or found["medications"] == []


def test_body_part_is_lowercased_without_laterality():
    assert Extraction(body_part="Right Eye").body_part == "eye"
    assert Extraction(body_part="Bilateral").body_part is None
