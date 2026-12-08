"""Privacy vs utility: what survives redaction, and what leaks through it?

Utility: how many medication mentions survive redaction. The reference list
(eval/med_reference.json) was built by the extraction rules from the
MEDICATIONS sections of the raw notes and then reviewed by hand. It is
independent of both NER models, but it is not independent hand labels.

Privacy: after redaction, every remaining name, place, organization or date
on the same notes is listed as a leak candidate. Each candidate is judged by
hand in eval/leak_review.json ("identifier" or "not_identifier"), and
identifiers_leaked counts the ones judged to be real identifiers.

Compares redaction settings and logs each to MLflow (experiment "redaction").
"""
import json
import re
from pathlib import Path

import mlflow

from extract import HEADERS, split_sections, usable
from ingest import DATA_DIR, load_notes
from redact import DATE_RE, get_nlp, redact_many
from schema import Extraction

REFERENCE_PATH = Path("eval/med_reference.json")
LEAK_REVIEW_PATH = Path("eval/leak_review.json")
LEAK_LABELS = {"PERSON", "GPE", "LOC", "FAC", "ORG", "DATE"}

N_REFERENCE_NOTES = 10

VARIANTS = {
    "before_keyword_filters_only": dict(use_medical_ner=False, redact_org=True),
    "scispacy_drug_protection": dict(use_medical_ner=True, redact_org=True),
    "scispacy_and_care_site_orgs_only": dict(use_medical_ner=True, redact_org=False),
}


def reference_medications(notes, n=N_REFERENCE_NOTES):
    """First n notes, one per specialty, whose raw MEDICATIONS section yields a usable list."""
    ref, specialties = {}, set()
    for note in notes:
        if note["medical_specialty"] in specialties:
            continue
        sections = split_sections(note["text"])
        for h in HEADERS["medications"]:
            value = sections.get(h, "")
            if usable("medications", value):
                names = {re.match(r"[A-Za-z][A-Za-z\-]+", m).group(0)
                         for m in Extraction(medications=value).medications
                         if re.match(r"[A-Za-z][A-Za-z\-]{2,}", m)}
                if names:
                    ref[note["note_id"]] = sorted(names)
                    specialties.add(note["medical_specialty"])
                break
        if len(ref) == n:
            break
    return ref


def leak_candidates(text):
    """Every remaining name, place, organization or specific date after redaction."""
    found = {(e.label_, e.text.strip()) for e in get_nlp()(text).ents
             if e.label_ in LEAK_LABELS and not re.fullmatch(r"\[\w+\]", e.text.strip())}
    found |= {("DATE_PATTERN", m.group(0)) for m in DATE_RE.finditer(text)}
    found |= {("YEAR", m.group(0)) for m in re.finditer(r"\b(?:19|20)\d{2}\b", text)}
    return sorted(found)


def count_mentions(name, text):
    return len(re.findall(rf"\b{re.escape(name)}\b", text, re.I))


def main():
    notes = load_notes()
    raw_by_id = {n["note_id"]: n["text"] for n in notes.to_dict("records")}
    ref = {int(k): v for k, v in json.loads(REFERENCE_PATH.read_text())["notes"].items()}
    review = json.loads(LEAK_REVIEW_PATH.read_text()) if LEAK_REVIEW_PATH.exists() else {}
    review.pop("_about", None)
    print(f"Reference: {sum(len(v) for v in ref.values())} medication names in notes {list(ref)}")
    all_candidates = {}

    mlflow.set_experiment("redaction")
    results = {}
    for name, options in VARIANTS.items():
        redacted, counts = redact_many(notes["text"].tolist(), **options)
        red_by_id = dict(zip(notes["note_id"], redacted))
        total = sum(count_mentions(m, raw_by_id[i]) for i, meds in ref.items() for m in meds)
        kept = sum(count_mentions(m, red_by_id[i]) for i, meds in ref.items() for m in meds)
        lost = sorted({m for i, meds in ref.items() for m in meds
                       if count_mentions(m, red_by_id[i]) < count_mentions(m, raw_by_id[i])})
        candidates = {i: leak_candidates(red_by_id[i]) for i in ref}
        flat = [(i, label, text) for i, cands in candidates.items() for label, text in cands]
        for _, label, text in flat:
            all_candidates[text] = label
        leaked = [(i, label, text) for i, label, text in flat if review.get(text) == "identifier"]
        unreviewed = sorted({text for _, _, text in flat if text not in review})
        metrics = {
            "med_mentions_reference": total,
            "med_mentions_survived": kept,
            "med_survival_pct": round(100 * kept / total, 1),
            "leak_candidates": len(flat),
            "identifiers_leaked": len(leaked),
            "leak_candidates_unreviewed": len(unreviewed),
            "entities_redacted": sum(counts.values()),
            **{f"redacted_{k.strip('[]').lower()}": v for k, v in counts.items()},
        }
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**options,
                               "reference": "rule-extracted MEDICATIONS sections, hand-reviewed",
                               "reference_notes": len(ref)})
            mlflow.log_metrics(metrics)
            mlflow.log_dict({"lost_medications": lost}, "lost_medications.json")
            mlflow.log_dict({"leak_candidates": {str(i): c for i, c in candidates.items()},
                             "identifiers_leaked": leaked, "unreviewed": unreviewed},
                            "leak_check.json")
        results[name] = {**metrics, "lost_medications": lost, "identifiers_leaked_list": leaked,
                         "leak_candidates_by_note": {str(i): c for i, c in candidates.items()}}
        print(f"{name:34s} drug survival {metrics['med_survival_pct']:5.1f}% ({kept}/{total})  "
              f"identifiers leaked {len(leaked)} of {len(flat)} candidates "
              f"({len(unreviewed)} unreviewed)  entities redacted {metrics['entities_redacted']}")
        if lost:
            print(f"{'':34s} lost drugs: {lost}")

    (DATA_DIR / "redaction_eval.json").write_text(json.dumps(results, indent=2))
    unreviewed_all = sorted(t for t in all_candidates if t not in review)
    if unreviewed_all:
        print(f"\n{len(unreviewed_all)} leak candidates need a judgment in {LEAK_REVIEW_PATH}:")
        for t in unreviewed_all:
            print(f"  {all_candidates[t]:13s} {t}")


if __name__ == "__main__":
    main()
