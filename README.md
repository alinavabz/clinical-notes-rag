# clinical-notes-rag

Question answering and structured extraction over clinical notes, with redaction before any text reaches an LLM and an evaluation of every stage.

- **Ask** a question about the notes and get a short answer that cites the note it came from, or "not found in the notes".
- **Extract** diagnosis, procedure, medications and body part from each note into SQLite, using rules first and an LLM only for what the rules can't fill.
- **Measure** retrieval, answers, extraction accuracy, LLM cost savings and redaction quality, with every run logged to MLflow.

> **Data:** 200 notes from the public [Medical Transcriptions (MTSamples)](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) dataset on Kaggle. These are sample transcriptions, not real patient records. This project is a portfolio piece and is **not for clinical use**.

## Architecture

```mermaid
flowchart LR
    CSV[mtsamples.csv<br/>first 200 notes] --> RED[redact.py<br/>spaCy NER + scispaCy<br/>drug protection]
    RED --> ING[ingest.py<br/>clean + token chunks]
    ING --> IDX[index.py<br/>MiniLM embeddings<br/>FAISS]
    IDX --> ASK[ask.py<br/>top-5 chunks + Claude<br/>cited answer]
    RED --> EXT[extract.py<br/>rules → LLM → Pydantic]
    EXT --> DB[(notes.db)]
    RED --> SPC[spacy_baseline.py<br/>no-LLM baseline]
    SPC --> DB
    ASK --> EVAL[eval.py]
    DB --> EVAL
    EVAL --> MLF[MLflow]
```

| File | What it does |
|---|---|
| `redact.py` | Replaces names, places, care-site organizations and specific dates with tags such as `[PERSON]`. Protects drug and disease names using scispaCy. |
| `ingest.py` | Cleans the notes, runs redaction and splits each note into overlapping token windows. |
| `index.py` | Embeds the chunks with all-MiniLM-L6-v2 and stores them in a FAISS index. |
| `ask.py` | Retrieves the top 5 chunks and answers with Claude, citing note_ids. |
| `extract.py` | Rules-first extraction with LLM fallback, Pydantic validation and SQLite storage. |
| `schema.py` | The Pydantic model that every extraction must pass. |
| `spacy_baseline.py` | The same four fields from scispaCy NER and heuristics, with no LLM. |
| `measure_redaction.py` | Privacy vs utility check for redaction (drug survival and leak check). |
| `eval.py` | Runs every evaluation and logs it to MLflow. |
| `queries.sql` | Example queries on `notes.db`. |

## Setup

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # includes the spaCy and scispaCy models
cp .env.example .env                   # then add your Anthropic API key
```

## How to run

```bash
python ingest.py                       # redact + chunk (500 tokens)
python ingest.py --chunk-size 250 --overlap 25
python index.py                        # FAISS index for 500-token chunks
python index.py --chunk-size 250

python ask.py "What antibiotic was the patient given?"

python extract.py                      # rules + LLM on all notes -> notes.db
python spacy_baseline.py               # baseline -> notes.db
python measure_redaction.py            # redaction privacy vs utility -> MLflow
python eval.py                         # all metrics -> MLflow, eval/results.md

sqlite3 -header -column notes.db < queries.sql
pytest
mlflow ui                              # browse the logged runs
```

## Results

RESULTS_PLACEHOLDER

![MLflow runs](mlflow.png)

### Privacy vs utility: redaction

General-purpose NER is not trained on clinical text. In its first version, the redaction step replaced drug names that it mistook for people, places or organizations (Coumadin, Crestor, Flomax and others). That hurt medication extraction for both the rules and the LLM. The fix keeps any span that scispaCy's `en_ner_bc5cdr_md` model tags as a drug or disease, and redacts organizations only when they look like a care site (hospital, clinic, radiology and so on).

Measured on 10 notes that have a MEDICATIONS section (logged in the MLflow experiment `redaction`):

| Redaction setting | Drug mentions surviving | Identifiers leaked | Entities redacted (200 notes) |
|---|---|---|---|
| Before: spaCy + keyword filters | 69.4% (34/49) | 0 | 491 |
| + scispaCy drug/disease protection | 100% (49/49) | 0 | 374 |
| + organizations only if care site (final) | 100% (49/49) | 0 | 296 |

- **The drug reference list is not a set of hand labels.** It was built by the extraction rules from the MEDICATIONS sections of the *raw, unredacted* notes (independent of both NER models) and then reviewed by hand: non-drug words such as "Include" and "Anesthesia" were removed ([eval/med_reference.json](eval/med_reference.json)).
- **Leak check.** After redaction, every remaining name, place, organization or date in those 10 notes was listed and judged by hand ([eval/leak_review.json](eval/leak_review.json)). The first run found 6 specific dates (for example `01/04/07` and `12/07`) and 1 facility name that got through *every* setting, because spaCy did not tag them. A regex pass for dates fixed that. All "identifiers leaked" numbers above are after that fix. The remaining candidates are ages under 90, durations, drug names, abbreviations and the dataset's own placeholders (X, XYZ).

### Rules first, LLM second: honest cost numbers

| | Fields filled by rules | LLM calls saved |
|---|---|---|
| Header rules only | 44.6% | 1.0% (2 of 200 notes) |
| + scispaCy "no drug in note" gate | 51.2% | 9.0% (18 of 200 notes) |

The rules fill about half of all fields, but they save few *whole* LLM calls, because almost every note is missing at least one field. The bottleneck is medications: only 12 of 200 notes have a MEDICATIONS section. The gate marks medications as empty by rule when scispaCy finds no drug anywhere in the note. Even when a call is needed, the LLM is asked only for the missing fields.

## Design decisions

**Chunking.** Each note is split into fixed windows of 500 tokens with 50 overlapping, counted with the embedding model's own tokenizer, so "500 tokens" means what the embedder sees. Alternatives were splitting on section headers (cleaner meaning, very uneven lengths) and recursive sentence splitting (fewer cut sentences, one more library). all-MiniLM-L6-v2 was trained on inputs of up to about 256 tokens and truncates there by default. Its limit is raised to 512 so whole 500-token chunks are embedded. Because 500 is past the training length, **the chunk-size experiment compares 250 vs 500** (instead of 300 vs 500): 250 fits inside what the model was trained on.

**Embedding model.** all-MiniLM-L6-v2: small (384 dimensions), fast on a laptop CPU, free, and the text never leaves the machine. A biomedical model (PubMedBERT-based) would know clinical vocabulary better. A hosted embedding API would likely rank better but sends text to a third party and costs per call.

**Vector store.** FAISS with exact inner-product search on normalized vectors (equal to cosine similarity). At a few hundred chunks, exact search takes about a millisecond, so an approximate index (HNSW, IVF) buys nothing. Chroma would add metadata filtering. pgvector would be the production choice, alongside the SQL data.

**Retrieval.** Dense top-k with k = 5: enough context for a one-note answer without flooding the prompt. Two next steps would help most. **Hybrid search** (BM25 plus dense): exact drug names and abbreviations are where embeddings blur. **Re-ranking** the top 20 with a cross-encoder: more precise ordering, at the cost of latency.

**LLM choice.** Claude Haiku 5.5 answers questions and extracts fields, at low effort. Both are short tasks grounded in text, it was accurate in testing, and it costs a fraction of larger models. Its output is graded by a **stronger judge, Claude Opus 5.5**. A judge that is the same model as, or weaker than, the one it grades tends to share its blind spots and to favor answers that read like its own. A stronger judge catches more real errors, and judging is a small number of calls, so the extra cost is small.

**Prompt.** The answer prompt says to use only the excerpts, cite every note_id used, reply exactly "not found in the notes" when the excerpts lack the answer, and never guess what a redaction tag hid. Excerpts are wrapped in tags carrying their note_id and specialty. The extraction prompt asks only for the missing fields and returns JSON, and the JSON is validated with Pydantic. Medication names the LLM returns are kept only if they appear in the note.

**Extraction rules.** Section headers (POSTOPERATIVE DIAGNOSIS, PROCEDURE, MEDICATIONS and their variants) fill fields first. **Diagnosis priority:** if a note has both, POSTOPERATIVE DIAGNOSIS wins because it is the final finding. Otherwise the order is PREOPERATIVE DIAGNOSIS, DIAGNOSIS, IMPRESSION, ASSESSMENT ("POSTOPERATIVE DIAGNOSIS: Same" falls through to the preoperative one). The hand labels follow the same rule. Section text that reads like prose or contains only redaction tags is rejected, so the LLM gets a chance to fill that field. Body part comes from an anatomy word list, including words that imply an organ (gastric → stomach, cholecystectomy → gallbladder).

**Evaluation metrics.**
- *Hit rate@5:* is the expected note among the top 5 retrieved? The dataset contains duplicate notes, so identical notes count as the same note.
- *Exact match:* does the reference answer appear, normalized, inside the generated answer? Strict, and it undercounts correct paraphrases.
- *LLM-as-judge:* Opus 5.5 decides if the answer contains the reference's key facts without contradicting it.
- *Extraction:* medications are scored by F1 over drug names. Body part counts as correct on a normalized match, with the judge for different wording. Diagnosis and procedure are scored by the judge for matching clinical meaning.

**When fine-tuning would beat RAG.** RAG fits when the answer lives in specific documents that change, and a citation is needed. Fine-tuning fits when the task is a fixed *format or skill* applied to any text, such as always extracting the same fields in a house style or using a specialty's shorthand, and there are thousands of labeled examples. Here, a small fine-tuned extractor could replace the LLM fallback at high volume to cut cost and latency. Question answering over a changing set of notes should stay retrieval-based.

## Limitations and privacy

- **Sample data only, not for clinical use.** MTSamples transcriptions are public examples, not patient records, and no output here should inform care.
- **Redaction can miss identifiers.** NER-based redaction is probabilistic. It was checked on 10 notes, not all 200. Allowlisting drug and disease spans trades a small risk (an identifier that is also a drug or disease name would be kept) for much better clinical utility. Real deployments need a dedicated de-identification system and human review.
- **Skewed sample.** "The first 200 notes" follows the CSV's ordering and is 78% Urology (156 notes), so results mostly reflect urology notes.
- **Small evaluation sets.** 15 questions and 10 labeled notes give wide uncertainty; one question is about 7 percentage points.
- **Reference quality.** The redaction drug reference is rule-derived and hand-reviewed, not independent labels, and the LLM judge can make mistakes of its own.
