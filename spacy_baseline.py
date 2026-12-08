"""No-LLM baseline: extract the same four fields with scispaCy NER plus simple heuristics.

- diagnosis:   first DISEASE entity (en_ner_bc5cdr_md)
- medications: all CHEMICAL entities (en_ner_bc5cdr_md)
- procedure:   first en_core_sci_sm entity that looks like a procedure (-ectomy, -oscopy, repair...)
- body_part:   first anatomy word, using the same list as the extraction rules

en_core_sci_sm on its own only labels spans as a generic ENTITY, so the typed
bc5cdr model is used where a type is needed. Results go to notes.db with
method = 'spacy'.
"""
import re
from functools import lru_cache

import spacy

from extract import BODY_PART_ALIASES, BODY_PART_RE, save
from ingest import load_redacted_notes
from redact import get_medical_nlp
from schema import FIELDS, Extraction

PROCEDURE_RE = re.compile(
    r"(?i)(ectomy|otomy|ostomy|oscopy|plasty|pexy|graphy|repair|biopsy|excision|resection"
    r"|implant|insertion|placement|removal|bypass|transplant|reconstruction|catheterization|injection)\b")


@lru_cache(maxsize=1)
def get_sci_nlp():
    return spacy.load("en_core_sci_sm")


def spacy_extract(text):
    bc5 = get_medical_nlp()(text)
    diseases = [e.text for e in bc5.ents if e.label_ == "DISEASE"]
    chemicals = [e.text for e in bc5.ents if e.label_ == "CHEMICAL"]
    procedures = [e.text for e in get_sci_nlp()(text).ents if PROCEDURE_RE.search(e.text)]
    m = BODY_PART_RE.search(text)
    body = BODY_PART_ALIASES.get(m.group(1).lower(), m.group(1).lower()) if m else None
    return Extraction(
        diagnosis=diseases[0] if diseases else None,
        procedure=procedures[0] if procedures else None,
        medications=chemicals,
        body_part=body,
    )


def run(note_ids=None):
    notes = load_redacted_notes()
    if note_ids is not None:
        notes = [n for n in notes if n["note_id"] in set(note_ids)]
    rows = []
    for note in notes:
        result = spacy_extract(note["text"])
        sources = {f: ("spacy" if getattr(result, f) else "none") for f in FIELDS}
        rows.append((note, result, sources, 0))
    save(rows, "spacy")
    return rows


if __name__ == "__main__":
    rows = run()
    filled = sum(1 for _, r, _, _ in rows for f in FIELDS if getattr(r, f))
    print(f"spaCy baseline: {len(rows)} notes, {100 * filled / (4 * len(rows)):.1f}% of fields filled, 0 LLM calls")
    for note, r, _, _ in rows[:3]:
        print(f"  note {note['note_id']}: {r.model_dump()}")
