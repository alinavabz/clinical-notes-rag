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
MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
         r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
SPECIFIC_DATE = re.compile(
    rf"\b(?:19|20)\d\d\b|\b\d{{1,2}}[/-]\d{{1,2}}(?:[/-]\d{{2,4}})?\b|\b{MONTH}(?=\s|,|$)",
    re.IGNORECASE,
)

# Dates caught by pattern even when spaCy misses them: 01/04/07, 12/07, 7/2008,
# March 3, 2021. Single-digit fractions like 2/4 or 3/6 (exam grades) and
# 70/30 (an insulin) are left alone.
DATE_RE = re.compile(
    r"\b(?:0?[1-9]|1[0-2])/(?:[0-2]?\d|3[01])/(?:\d{2}|\d{4})\b"   # 01/04/07, 1/4/2007
    r"|\b(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}\b"                       # 7/2008
    r"|\b(?:0?[1-9]|1[0-2])/\d{2}\b(?!/)"                            # 12/07
    rf"|\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+(?:19|20)\d{{2}})?\b",  # March 3, 2021
    re.IGNORECASE,
)


# Organizations are kept unless they look like a care site, which can help
# identify a patient ("Mercy Hospital", "Fairfield County Bariatrics Clinic").
CARE_SITE = re.compile(
    r"(?i)\b(hospital|clinic|medical|center|centre|university|health|institute|bariatrics"
    r"|radiology|imaging|surgery|surgical|laboratory|labs?|pharmacy)\b")


@lru_cache(maxsize=1)
def get_nlp():
    # Only NER is needed; disabling the rest makes it much faster.
    return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler"])


@lru_cache(maxsize=1)
def get_medical_nlp():
    """scispaCy model trained to find CHEMICAL (drugs) and DISEASE mentions."""
    return spacy.load("en_ner_bc5cdr_md")


def medical_spans(text):
    # Ignore 1-2 letter hits: scispaCy reads the name "Al" as aluminium, and no drug name is that short.
    return [(e.start_char, e.end_char) for e in get_medical_nlp()(text).ents if len(e.text.strip()) >= 3]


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
    if label in ("PERSON", "ORG") and words and all(w in allowlist for w in words):
        return False  # drugs and devices tagged as names: "Coumadin", "Vicryl"
    return True


def _trim_start(ent):
    """spaCy sometimes pulls a leading word into a DATE ("Seen March 3"); drop it."""
    if ent.label_ != "DATE":
        return ent.start_char
    for tok in ent:
        if tok.like_num or re.fullmatch(MONTH, tok.text, re.I):
            return tok.idx
    return ent.start_char


def redact(text, nlp=None, allowlist=None, use_medical_ner=True, redact_org=False):
    """Return (redacted_text, Counter of redacted tags).

    use_medical_ner: skip any span that overlaps a drug or disease found by scispaCy.
    redact_org: when False (default), only organizations that look like a care site
        are redacted. Most other ORG hits here were drugs and devices, and an
        organization name is not a HIPAA Safe Harbor identifier on its own.
    """
    nlp = nlp or get_nlp()
    allowlist = load_medical_allowlist() if allowlist is None else allowlist
    doc = nlp(text)
    protected = medical_spans(text) if use_medical_ner else []
    spans = []  # (start, end, tag)
    for ent in doc.ents:
        if ent.label_ == "ORG" and not redact_org and not CARE_SITE.search(ent.text):
            continue
        if any(ent.start_char < end and start < ent.end_char for start, end in protected):
            continue
        if should_redact(ent, text, allowlist):
            spans.append((_trim_start(ent), ent.end_char, LABEL_TO_TAG[ent.label_]))
    for m in DATE_RE.finditer(text):
        if not any(m.start() < end and start < m.end() for start, end, _ in spans):
            spans.append((m.start(), m.end(), "[DATE]"))

    counts = Counter()
    pieces, last = [], 0
    for start, end, tag in sorted(spans):
        if start < last:
            continue
        pieces.append(text[last:start])
        pieces.append(tag)
        last = end
        counts[tag] += 1
    pieces.append(text[last:])
    return "".join(pieces), counts


def redact_many(texts, **options):
    """Redact a list of texts. Returns (list_of_texts, total Counter)."""
    nlp, allowlist = get_nlp(), load_medical_allowlist()
    out, total = [], Counter()
    for text in texts:
        red, counts = redact(text, nlp, allowlist, **options)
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
