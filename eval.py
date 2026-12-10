"""Evaluate retrieval, answers and extraction; log everything to MLflow.

Inputs (filled by hand):
  eval/questions.csv  question, expected_note_id, expected_answer
  eval/labels.csv     note_id, diagnosis, procedure, medications, body_part

Reports:
  - RAG: retrieval hit rate@5 and answer correctness (exact match + LLM-as-judge),
    for chunk sizes 250 and 500
  - Extraction accuracy on the labeled notes: rules+LLM vs LLM only vs spaCy
  - % of LLM calls saved by the rules, entities redacted, redaction privacy/utility
Writes eval/results.json and eval/results.md.
"""
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import mlflow
import pandas as pd

import extract
import spacy_baseline
from ask import NOT_FOUND, answer
from ingest import DATA_DIR, load_redacted_notes
from llm import JUDGE_MODEL, MODEL, complete
from schema import FIELDS

EVAL_DIR = Path("eval")
CHUNK_SIZES = [250, 500]
K = 5
METHODS = ["rules_llm", "llm_only", "spacy"]


def read_hand_csv(path):
    """Read a CSV that may start with # comment lines; drop the EXAMPLE row."""
    lines = [l for l in Path(path).read_text().splitlines() if not l.lstrip().startswith("#")]
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines)), dtype=str).fillna("")
    first = df.columns[0]
    return df[df[first].str.strip().str.upper() != "EXAMPLE"].reset_index(drop=True)


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()


# ------------------------------------------------------------------ judge

JUDGE_SYSTEM = """You grade answers against a reference answer written by a person.
Mark "correct" if the answer contains the reference's key facts and does not contradict it;
extra correct detail and different wording are fine. If the reference says the answer
is not in the notes, mark "correct" only if the answer also says it was not found.
Reply with only JSON: {"verdict": "correct" or "incorrect", "reason": "<short>"}"""

FIELD_JUDGE_SYSTEM = """You compare two values of one field extracted from a clinical note.
Mark "match" if they mean the same clinical thing (synonyms, abbreviations, extra or missing
minor detail such as laterality wording are fine); "no_match" otherwise. If both are empty,
it is a match. Reply with only JSON: {"verdict": "match" or "no_match"}"""


def judge(system, user):
    reply = complete(system, user, max_tokens=500, model=JUDGE_MODEL)
    m = re.search(r'"verdict"\s*:\s*"(\w+)"', reply)
    return m.group(1) if m else "incorrect"


# ------------------------------------------------------------------ RAG

def duplicate_groups():
    """Notes with identical text count as the same note for retrieval."""
    by_text = defaultdict(set)
    for n in load_redacted_notes():
        by_text[n["text"]].add(n["note_id"])
    return {i: group for group in by_text.values() for i in group}


def eval_rag(questions, chunk_size, dups):
    rows = []
    for q in questions.itertuples():
        # No expected note means the answer is in no note ("not found in the notes"):
        # such questions are left out of hit rate but still graded on the answer.
        expected_id = int(q.expected_note_id) if q.expected_note_id.strip() else None
        result = answer(q.question, k=K, chunk_size=chunk_size)
        hit = None
        if expected_id is not None:
            same = dups.get(expected_id, {expected_id})
            hit = any(i in same for i in result["retrieved_note_ids"])
        exp_tokens = " ".join(normalize(q.expected_answer))
        exact = exp_tokens in " ".join(normalize(result["answer"])) if exp_tokens else False
        verdict = judge(JUDGE_SYSTEM, f"Question: {q.question}\nReference answer: {q.expected_answer}\n"
                                      f"Answer to grade: {result['answer']}")
        rows.append({"question": q.question, "expected_note_id": expected_id,
                     "retrieved": result["retrieved_note_ids"], "hit": hit,
                     "answer": result["answer"], "exact_match": exact,
                     "judge_correct": verdict == "correct"})
    n = len(rows)
    answerable = [r for r in rows if r["hit"] is not None]
    metrics = {
        "hit_rate_at_5": sum(r["hit"] for r in answerable) / len(answerable),
        "answerable_questions": len(answerable),
        "exact_match": sum(r["exact_match"] for r in rows) / n,
        "judge_accuracy": sum(r["judge_correct"] for r in rows) / n,
        "questions": n,
    }
    return metrics, rows


# ------------------------------------------------------------------ extraction

def med_names(value):
    items = value if isinstance(value, list) else [v for v in str(value).split(";")]
    return {normalize(i)[0] for i in items if normalize(i)}


def field_correct(field, predicted, gold):
    if field == "medications":
        p, g = med_names(predicted), med_names(gold)
        if not p and not g:
            return 1.0
        if not p or not g:
            return 0.0
        precision, recall = len(p & g) / len(p), len(p & g) / len(g)
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p, g = " ".join(normalize(predicted or "")), " ".join(normalize(gold))
    if field == "body_part":
        alias = extract.BODY_PART_ALIASES
        p, g = alias.get(p, p), alias.get(g, g)
        if p == g or (p and g and (p in g or g in p)):
            return 1.0
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    if p == g:
        return 1.0
    # Different wording ("nasal mucosa" vs "nose"): let the judge decide.
    verdict = judge(FIELD_JUDGE_SYSTEM, f"Field: {field}\nReference: {gold}\nExtracted: {predicted}")
    return float(verdict == "match")


def eval_extraction(labels):
    ids = [int(i) for i in labels["note_id"]]
    extract.run("rules_llm", ids)
    extract.run("llm_only", ids)
    spacy_baseline.run(ids)
    con = sqlite3.connect(extract.DB_PATH)
    scores, detail = {}, []
    for method in METHODS:
        per_field = defaultdict(list)
        for row in labels.itertuples():
            pred = con.execute(
                "SELECT diagnosis, procedure, medications, body_part FROM extractions "
                "WHERE note_id = ? AND method = ?", (int(row.note_id), method)).fetchone()
            pred = dict(zip(FIELDS, pred))
            pred["medications"] = json.loads(pred["medications"] or "[]")
            for f in FIELDS:
                s = field_correct(f, pred[f], getattr(row, f))
                per_field[f].append(s)
                detail.append({"method": method, "note_id": int(row.note_id), "field": f,
                               "predicted": pred[f], "gold": getattr(row, f), "score": s})
        scores[method] = {f: sum(v) / len(v) for f, v in per_field.items()}
        scores[method]["overall"] = sum(scores[method][f] for f in FIELDS) / len(FIELDS)
    con.close()
    return scores, detail


def llm_calls_saved():
    con = sqlite3.connect(extract.DB_PATH)
    rows = con.execute("SELECT diagnosis_source, procedure_source, medications_source, body_part_source, "
                       "llm_called FROM extractions WHERE method = 'rules_llm'").fetchall()
    con.close()
    calls = sum(r[-1] for r in rows)
    fields = [s for r in rows for s in r[:-1]]
    return {"notes": len(rows), "llm_calls": calls,
            "llm_calls_saved_pct": 100 * (len(rows) - calls) / len(rows),
            "fields_from_rules_pct": 100 * fields.count("rules") / len(fields)}


# ------------------------------------------------------------------ main

def main():
    mlflow.set_experiment("evaluation")
    results = {"model": MODEL, "judge_model": JUDGE_MODEL}

    questions = read_hand_csv(EVAL_DIR / "questions.csv")
    questions = questions[questions["question"].str.strip() != ""]
    if len(questions):
        dups = duplicate_groups()
        results["rag"] = {}
        for size in CHUNK_SIZES:
            metrics, rows = eval_rag(questions, size, dups)
            with mlflow.start_run(run_name=f"rag_chunk_{size}"):
                mlflow.log_params({"chunk_size": size, "overlap": size // 10, "top_k": K,
                                   "embedding_model": "all-MiniLM-L6-v2", "llm": MODEL,
                                   "judge_model": JUDGE_MODEL})
                mlflow.log_metrics(metrics)
                mlflow.log_dict({"rows": rows}, "rag_answers.json")
            results["rag"][size] = metrics
            print(f"RAG chunk {size}: " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.items()))
    else:
        print("eval/questions.csv has no questions yet; skipping RAG evaluation.")

    labels = read_hand_csv(EVAL_DIR / "labels.csv")
    if len(labels):
        scores, detail = eval_extraction(labels)
        with mlflow.start_run(run_name="extraction"):
            mlflow.log_params({"labeled_notes": len(labels), "llm": MODEL, "judge_model": JUDGE_MODEL})
            for method, s in scores.items():
                mlflow.log_metrics({f"{method}_{k}": v for k, v in s.items()})
            mlflow.log_dict({"detail": detail}, "extraction_detail.json")
        results["extraction"] = scores
        for method, s in scores.items():
            print(f"Extraction {method:9s}: " + ", ".join(f"{k}={v:.2f}" for k, v in s.items()))
    else:
        print("eval/labels.csv has no labeled notes yet; skipping extraction accuracy.")

    # Cost and privacy numbers from the full 200-note runs.
    results["rules"] = llm_calls_saved()
    redaction_counts = json.loads((DATA_DIR / "redaction_stats.json").read_text())
    results["entities_redacted"] = sum(redaction_counts.values())
    redaction_eval = json.loads((DATA_DIR / "redaction_eval.json").read_text())
    final = redaction_eval["scispacy_and_care_site_orgs_only"]
    results["redaction"] = {
        "drug_survival_before_pct": redaction_eval["before_keyword_filters_only"]["med_survival_pct"],
        "drug_survival_after_pct": final["med_survival_pct"],
        "identifiers_leaked": final["identifiers_leaked"],
    }
    with mlflow.start_run(run_name="cost_and_privacy"):
        mlflow.log_metrics({**results["rules"], "entities_redacted": results["entities_redacted"],
                            **results["redaction"]})
    print(f"Rules: {results['rules']}")
    print(f"Entities redacted: {results['entities_redacted']}; redaction: {results['redaction']}")

    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2))
    (EVAL_DIR / "results.md").write_text(results_table(results))
    print(f"\nWrote {EVAL_DIR}/results.json and {EVAL_DIR}/results.md")


def results_table(r):
    out = []
    if "rag" in r:
        out += ["| Chunk size | Hit rate@5 | Exact match | LLM-judge accuracy | Questions |",
                "|---|---|---|---|---|"]
        for size, m in r["rag"].items():
            out.append(f"| {size} | {m['hit_rate_at_5']:.0%} | {m['exact_match']:.0%} | "
                       f"{m['judge_accuracy']:.0%} | {m['questions']} |")
        out.append("")
    if "extraction" in r:
        names = {"rules_llm": "Rules + LLM", "llm_only": "LLM only", "spacy": "spaCy baseline"}
        out += ["| Method | Diagnosis | Procedure | Medications (F1) | Body part | Overall |",
                "|---|---|---|---|---|---|"]
        for method, s in r["extraction"].items():
            out.append(f"| {names[method]} | {s['diagnosis']:.0%} | {s['procedure']:.0%} | "
                       f"{s['medications']:.0%} | {s['body_part']:.0%} | {s['overall']:.0%} |")
        out.append("")
    rules = r["rules"]
    out += [f"- LLM calls saved by rules: {rules['llm_calls_saved_pct']:.1f}% "
            f"({rules['notes'] - rules['llm_calls']} of {rules['notes']} notes); "
            f"fields filled by rules: {rules['fields_from_rules_pct']:.1f}%",
            f"- Entities redacted: {r['entities_redacted']}; drug mentions surviving redaction: "
            f"{r['redaction']['drug_survival_before_pct']:.1f}% before fix, "
            f"{r['redaction']['drug_survival_after_pct']:.1f}% after; identifiers leaked: "
            f"{r['redaction']['identifiers_leaked']}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
