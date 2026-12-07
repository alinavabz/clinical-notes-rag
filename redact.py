"""Redact identifying entities from clinical text with spaCy NER.

Names, dates, places and organizations are replaced with tags such as
[PERSON] or [DATE] before any text is sent to an LLM.

spaCy's general English model was not trained on clinical text and tags many
drugs, devices and conditions as people, places or organizations (e.g.
"Coumadin" -> PERSON, "hematuria" -> GPE). Redacting those would destroy the
medical content, so a few filters skip entities that are clearly not
identifiers. This trades a little recall (some identifiers can slip through)
for much better precision.
"""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd
import spacy

RAW_CSV = Path("data/mtsamples.csv")

# spaCy label -> replacement tag
LABEL_TO_TAG = {
    "PERSON": "[PERSON]",
    "DATE": "[DATE]",
    "GPE": "[LOCATION]",
    "LOC": "[LOCATION]",
    "FAC": "[LOCATION]",
    "ORG": "[ORGANIZATION]",
}

# A DATE entity is only redacted if it pins down a specific date.
MONTHS = r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
SPECIFIC_DATE = re.compile(
    rf"\b(19|20)\d\d\b|\b\d{{1,2}}[/-]\d{{1,2}}([/-]\d{{2,4}})?\b|\b({MONTHS})[a-z]*\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def get_nlp():
    # Only NER is needed; disabling the rest makes it much faster.
    return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler"])


@lru_cache(maxsize=1)
def load_medical_allowlist(csv_path=RAW_CSV):
    """Medical vocabulary from the dataset's own `keywords` column."""
    if not Path(csv_path).exists():
        return frozenset()
    words = set()
    for kw in pd.read_csv(csv_path, usecols=["keywords"])["keywords"].dropna():
        for term in kw.split(","):
            words.update(w for w in re.findall(r"[a-z][a-z\-]+", term.lower()) if len(w) > 3)
    return frozenset(words)


def _is_section_header(ent, text):
    """All-caps section headers like 'DESCRIPTION:' that the rules depend on."""
    return ent.text.isupper() and text[ent.end_char:ent.end_char + 2].lstrip().startswith(":")


def should_redact(ent, text, allowlist):
    label = ent.label_
    if label not in LABEL_TO_TAG:
        return False
    if label == "DATE":
        return bool(SPECIFIC_DATE.search(ent.text))
    if not ent.text[:1].isupper():
        return False  # proper nouns are capitalized; "anesthesia", "hernia" are not
    if _is_section_header(ent, text):
        return False
    if ent.text.isupper() and len(ent.text) <= 5:
        return False  # acronyms like DVT, PSA, and placeholders like X, XYZ
    words = re.findall(r"[a-z][a-z\-]+", ent.text.lower())
    if words and all(w in allowlist for w in words):
        return False  # drugs, devices, conditions: "Coumadin", "Vicryl", "Hematuria"
    return True


def redact(text, nlp=None, allowlist=None):
    """Return (redacted_text, Counter of redacted tags)."""
    nlp = nlp or get_nlp()
    allowlist = load_medical_allowlist() if allowlist is None else allowlist
    doc = nlp(text)
    counts = Counter()
    pieces, last = [], 0
    for ent in doc.ents:
        if not should_redact(ent, text, allowlist):
            continue
        tag = LABEL_TO_TAG[ent.label_]
        pieces.append(text[last:ent.start_char])
        pieces.append(tag)
        last = ent.end_char
        counts[tag] += 1
    pieces.append(text[last:])
    return "".join(pieces), counts


def redact_many(texts):
    """Redact a list of texts. Returns (list_of_texts, total Counter)."""
    nlp, allowlist = get_nlp(), load_medical_allowlist()
    out, total = [], Counter()
    for text in texts:
        red, counts = redact(text, nlp, allowlist)
        out.append(red)
        total += counts
    return out, total


if __name__ == "__main__":
    sample = (
        "Patient John Smith was seen on March 3, 2021 at Mercy Hospital in Denver. "
        "He was started on Coumadin today. DIAGNOSIS: Hematuria. DVT prophylaxis given."
    )
    red, counts = redact(sample)
    print(red)
    print(dict(counts))
