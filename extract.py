"""Extract {diagnosis, procedure, medications, body_part} from each note.

Rules first, LLM second: section headers such as "POSTOPERATIVE DIAGNOSIS:"
fill what they can, and the LLM is only called for the fields still empty.
Every result is validated with the Pydantic model in schema.py and saved to
SQLite (notes.db, table `extractions`) with the source of each field.

Usage:
  python extract.py                      # rules + LLM on all 200 sampled notes
  python extract.py --mode llm_only      # LLM for every field (comparison)
  python extract.py --mode rules_only    # no API calls
  python extract.py --note-ids 0 5 12    # a subset
"""
import argparse
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError

from ingest import load_redacted_notes
from llm import complete
from redact import get_medical_nlp
from schema import FIELDS, Extraction

DB_PATH = "notes.db"

# ---------------------------------------------------------------- rules

# Header names (after normalizing plurals) mapped to fields, in priority order.
HEADERS = {
    # Diagnosis priority: POSTOPERATIVE (the final finding) > PREOPERATIVE >
    # DIAGNOSIS > IMPRESSION > ASSESSMENT. Labels in eval/labels.csv follow the same rule.
    "diagnosis": [
        "POSTOPERATIVE DIAGNOSIS", "POSTOP DIAGNOSIS",
        "PREOPERATIVE DIAGNOSIS", "PREOP DIAGNOSIS",
        "DIAGNOSIS", "FINAL DIAGNOSIS", "DISCHARGE DIAGNOSIS", "ADMITTING DIAGNOSIS",
        "IMPRESSION", "IMPRESSION/PLAN",
        "ASSESSMENT", "ASSESSMENT AND PLAN",
    ],
    "procedure": [
        "PROCEDURE", "PROCEDURE PERFORMED", "NAME OF PROCEDURE", "TITLE OF PROCEDURE",
        "OPERATIVE PROCEDURE", "OPERATION", "OPERATION PERFORMED", "NAME OF OPERATION",
        "TITLE OF OPERATION",
    ],
    "medications": [
        "MEDICATION", "CURRENT MEDICATION", "DISCHARGE MEDICATION", "MEDICATION ON ADMISSION",
        "HOME MEDICATION",
    ],
}

# A section header is a run of capital letters ending in a colon.
HEADER_RE = re.compile(r"([A-Z][A-Z ,/&()\-]*[A-Z])\s*:")

BODY_PARTS = [
    "abdomen", "ankle", "appendix", "arm", "artery", "back", "bladder", "bowel", "brain",
    "breast", "cervix", "chest", "colon", "coronary", "ear", "elbow", "esophagus", "eye",
    "foot", "gallbladder", "groin", "hand", "head", "heart", "hip", "kidney", "knee",
    "larynx", "leg", "liver", "lumbar", "lung", "neck", "nose", "ovary", "pancreas", "pelvis",
    "penis", "prostate", "rectum", "scrotum", "shoulder", "sinus", "skin", "spine",
    "stomach", "testis", "testicle", "thigh", "throat", "thyroid", "tonsil", "ureter",
    "urethra", "uterus", "vagina", "vas deferens", "vein", "wrist",
]
# Adjectives and procedure names that point to a body part.
BODY_PART_ALIASES = {
    "gastric": "stomach", "renal": "kidney", "nephrectomy": "kidney", "hepatic": "liver",
    "cardiac": "heart", "pulmonary": "lung", "cerebral": "brain", "colonic": "colon",
    "colonoscopy": "colon", "colectomy": "colon", "nasal": "nose", "mammary": "breast",
    "mastectomy": "breast", "testicular": "testis", "vasectomy": "vas deferens",
    "cystoscopy": "bladder", "appendectomy": "appendix", "cholecystectomy": "gallbladder",
    "hysterectomy": "uterus", "prostatectomy": "prostate", "tonsillectomy": "tonsil",
    "thyroidectomy": "thyroid", "laryngoscopy": "larynx", "bronchoscopy": "lung",
    "endoscopy": "esophagus", "esophageal": "esophagus", "urethral": "urethra",
    "ureteral": "ureter", "inguinal": "groin", "umbilical": "abdomen", "abdominal": "abdomen",
    "spinal": "spine", "vertebral": "spine", "ocular": "eye", "cataract": "eye",
}
BODY_PART_RE = re.compile(
    r"\b(" + "|".join(sorted(BODY_PARTS + list(BODY_PART_ALIASES), key=len, reverse=True)) + r")s?\b", re.I)


TAG_RE = re.compile(r"\[(PERSON|DATE|LOCATION|ORGANIZATION)\]")
PROSE_START = re.compile(r"(?i)^(i|he|she|we|they|the patient|patient|this|there)\b")


def usable(field, value):
    """Reject section content that is prose or redaction debris rather than a field value."""
    if not value or re.match(r"(?i)same\b", value):  # "POSTOPERATIVE DIAGNOSIS: Same"
        return False
    if field == "medications":
        items = Extraction(medications=value).medications
        return bool(items) and all(not TAG_RE.search(i) and len(i.split()) <= 6 for i in items)
    return len(value) <= 250 and not PROSE_START.match(value) and TAG_RE.sub("", value).strip(" .,;") != ""


def normalize_header(h):
    h = re.sub(r"\s+", " ", h.strip())
    return re.sub(r"(DIAGNOS)ES\b", r"\1IS", re.sub(r"(PROCEDURE|OPERATION|MEDICATION)S\b", r"\1", h))


def split_sections(text):
    """Return {normalized header: content} for every header in the note."""
    matches = list(HEADER_RE.finditer(text))
    sections = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        header = normalize_header(m.group(1))
        sections.setdefault(header, text[m.end():end].strip())
    return sections


def mentions_drug(text):
    return any(e.label_ == "CHEMICAL" for e in get_medical_nlp()(text).ents)


def rule_extract(text):
    """Fill what the section headers allow. Returns a dict with only the found fields."""
    sections = split_sections(text)
    found = {}
    for field, headers in HEADERS.items():
        for h in headers:
            value = sections.get(h, "")
            if usable(field, value):
                found[field] = value
                break
    # No medication section and no drug mention at all (per scispaCy): the
    # medication list is empty by rule, so the LLM is not needed for it.
    if "medications" not in found and not mentions_drug(text):
        found["medications"] = []
    for source in (found.get("procedure"), found.get("diagnosis")):
        m = BODY_PART_RE.search(source or "")
        if m:
            word = m.group(1).lower()
            found["body_part"] = BODY_PART_ALIASES.get(word, word)
            break
    return found


# ---------------------------------------------------------------- LLM

FIELD_DESCRIPTIONS = {
    "diagnosis": "the main diagnosis or diagnoses (short text), or null. If the note has both, use the POSTOPERATIVE diagnosis; otherwise prefer PREOPERATIVE, then DIAGNOSIS, then IMPRESSION, then ASSESSMENT",
    "procedure": "the main procedure or operation performed (short text), or null",
    "medications": "list of every medication the note mentions (current, tried before, given during "
                   "the procedure, or prescribed), with dose if stated; [] if none mentioned",
    "body_part": "the main body part or organ involved (one or two words), or null",
}

SYSTEM = """You extract structured fields from a clinical note.
Use only what the note says; return null (or [] for medications) when a field is not stated.
Tags like [PERSON] or [ORGANIZATION] are redacted words. Never include them and never
guess what they were: if a medication name is redacted, leave it out.
Reply with only a JSON object containing exactly the requested keys."""


def llm_extract(text, fields):
    spec = "\n".join(f'- "{f}": {FIELD_DESCRIPTIONS[f]}' for f in fields)
    user = f"<note>\n{text}\n</note>\n\nExtract these keys:\n{spec}"
    reply = complete(SYSTEM, user, max_tokens=1500)
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    out = {f: data.get(f) for f in fields}
    if isinstance(out.get("medications"), list):
        out["medications"] = [m for m in out["medications"] if grounded(m, text)]
    return out


def grounded(medication, text):
    """Keep a medication only if its name appears in the note (blocks guessed names)."""
    name = re.split(r"[\s(]", str(medication).strip(), maxsplit=1)[0]
    return bool(name) and name.lower() in text.lower()


# ---------------------------------------------------------------- pipeline

def extract_note(note, mode="rules_llm"):
    """Returns (validated Extraction, {field: source}, number of LLM calls made)."""
    values, sources = {}, {}
    if mode in ("rules_llm", "rules_only"):
        values = rule_extract(note["text"])
        sources = {f: "rules" for f in values}

    # Validate the rule output first, so a junk rule value counts as missing.
    ruled = set(values)
    try:
        values = Extraction(**values).model_dump()
    except ValidationError:
        values, sources, ruled = {}, {}, set()
    missing = [f for f in FIELDS if not values.get(f) and not (f == "medications" and f in ruled)]
    sources = {f: s for f, s in sources.items() if f not in missing}

    calls = 0
    if missing and mode != "rules_only":
        calls = 1
        llm_values = llm_extract(note["text"], missing)
        for f in missing:
            values[f] = llm_values.get(f)
            sources[f] = "llm"
    try:
        result = Extraction(**{f: values.get(f) for f in FIELDS})
    except ValidationError as e:
        print(f"note {note['note_id']}: validation failed, storing empty result ({e.error_count()} errors)")
        result = Extraction()
    for f in FIELDS:
        if not getattr(result, f) and sources.get(f) != "rules":
            sources[f] = "none"
    return result, sources, calls


def save(rows, mode):
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS extractions (
            note_id INTEGER, medical_specialty TEXT, method TEXT,
            diagnosis TEXT, diagnosis_source TEXT,
            procedure TEXT, procedure_source TEXT,
            medications TEXT, medications_source TEXT,
            body_part TEXT, body_part_source TEXT,
            llm_called INTEGER,
            PRIMARY KEY (note_id, method)
        )""")
    con.executemany(
        "INSERT OR REPLACE INTO extractions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(n["note_id"], n["medical_specialty"], mode,
          r.diagnosis, s["diagnosis"], r.procedure, s["procedure"],
          json.dumps(r.medications), s["medications"], r.body_part, s["body_part"], calls)
         for n, r, s, calls in rows])
    con.commit()
    con.close()


def run(mode="rules_llm", note_ids=None, workers=8):
    notes = load_redacted_notes()
    if note_ids is not None:
        wanted = set(note_ids)
        notes = [n for n in notes if n["note_id"] in wanted]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda n: extract_note(n, mode), notes))
    rows = [(n, r, s, c) for n, (r, s, c) in zip(notes, results)]
    save(rows, mode)

    n = len(rows)
    calls = sum(c for *_, c in rows)
    field_sources = [s[f] for *_, s, _ in rows for f in FIELDS]
    stats = {
        "notes": n,
        "llm_calls": calls,
        "llm_calls_saved_pct": round(100 * (n - calls) / n, 1) if n else 0.0,
        "fields_from_rules_pct": round(100 * field_sources.count("rules") / len(field_sources), 1),
        "fields_from_llm_pct": round(100 * field_sources.count("llm") / len(field_sources), 1),
        "fields_empty_pct": round(100 * field_sources.count("none") / len(field_sources), 1),
    }
    return rows, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rules_llm", "llm_only", "rules_only"], default="rules_llm")
    parser.add_argument("--note-ids", type=int, nargs="*")
    args = parser.parse_args()
    _, stats = run(args.mode, args.note_ids)
    print(json.dumps(stats, indent=2))
    if args.mode == "rules_llm":
        print(f"\nRules saved {stats['llm_calls_saved_pct']}% of LLM calls "
              f"({stats['notes'] - stats['llm_calls']} of {stats['notes']} notes needed no LLM call).")
