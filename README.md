# clinical-notes-rag

Question answering and structured extraction over clinical notes, with redaction before any text reaches an LLM and an evaluation of every stage.

- **Ask** a question about the notes and get a short answer that cites the note it came from, or "not found in the notes".
- **Extract** diagnosis, procedure, medications and body part from each note into SQLite, using rules first and an LLM only for what the rules can't fill.
- **Measure** retrieval, answers, extraction accuracy, LLM cost savings and redaction quality, with every run logged to MLflow.

> **Data:** 200 public sample transcriptions across 29 specialties (a stratified random sample, 6 or 7 per specialty) from [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) (Kaggle), not real patient records. A portfolio project, **not for clinical use**.

## Key results

- **Drug names surviving redaction: 58% → 100%** after adding a medical NER model (scispaCy) so drugs are not mistaken for names or places.
- **1 identifier leaked** on 10 hand-checked notes: an employer name, kept on purpose because redacting all organizations costs drug names. The same check caught and fixed a relative's name and 6 dates.
- **Extraction accuracy on 10 hand-labeled notes: LLM only 77%, rules + LLM 65%, spaCy baseline 42%.** Rules first saves 5% of LLM calls but costs 12 points here, mostly because the rules read only the MEDICATIONS section (see *Rules first* under Details).
- **Retrieval hit rate@5: 100%** on the 13 answerable questions at both chunk sizes. Answers judged correct: 100% with 500-token chunks, 93% with 250 (15 questions, 2 of them with no answer in the notes).

![Drug survival and entities redacted across the three redaction settings](docs/redaction.png)

<p><img src="docs/extraction_accuracy.png" alt="Extraction accuracy per field: rules + LLM, LLM only, spaCy baseline" width="59%"> <img src="docs/rag_chunk_size.png" alt="Hit rate@5 and LLM-judge accuracy for 250 and 500-token chunks" width="39%"></p>

<details>
<summary><b>Results tables</b> (from <code>eval/results.md</code>, logged to MLflow)</summary>

| Chunk size | Hit rate@5 | Exact match | LLM-judge accuracy | Questions |
|---|---|---|---|---|
| 250 | 100% | 80% | 93% | 15 |
| 500 | 100% | 93% | 100% | 15 |

| Method | Diagnosis | Procedure | Medications (F1) | Body part | Overall |
|---|---|---|---|---|---|
| Rules + LLM | 80% | 50% | 70% | 60% | 65% |
| LLM only | 90% | 60% | 79% | 80% | 77% |
| spaCy baseline | 30% | 40% | 69% | 30% | 42% |

- LLM calls saved by rules: 5.0% (10 of 200 notes); fields filled by rules: 36.4%.
- Entities redacted: 420; drug mentions surviving redaction: 58.3% before the fix, 100% after; identifiers leaked: 1.
- Hit rate counts the 13 answerable questions; exact match and judge accuracy count all 15. Models: Claude Haiku 5.5 answers and extracts, Claude Opus 5.5 judges.

</details>

## Architecture

```mermaid
flowchart LR
    CSV[mtsamples.csv<br/>stratified sample<br/>200 notes, 29 specialties] --> RED[redact.py<br/>spaCy NER + scispaCy<br/>drug protection]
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

<details>
<summary><b>What each file does</b></summary>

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
| `make_charts.py` | Draws the README charts in `docs/`. |
| `queries.sql` | Example queries on `notes.db`. |

</details>

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.9+
pip install -r requirements.txt        # includes the spaCy and scispaCy models
cp .env.example .env                   # then add your Anthropic API key

python ingest.py && python index.py    # redact, chunk (500 tokens), build the FAISS index
python ask.py "What antibiotic was the patient given?"
python extract.py                      # rules + LLM on all notes -> notes.db
```

<details>
<summary><b>All commands</b></summary>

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
python make_charts.py redaction        # docs/redaction.png
python make_charts.py results          # docs/extraction_accuracy.png, docs/rag_chunk_size.png

sqlite3 -header -column notes.db < queries.sql
pytest
mlflow ui                              # browse the logged runs
```

</details>

## Details

<details>
<summary><b>Sample: how the 200 notes were chosen</b></summary>

The 200 notes are a stratified random sample, so no single specialty dominates the results (`stratified_sample` in `ingest.py`):

- **Seed 42**, so the sample is the same on every run.
- **Specialties with fewer than 20 notes are skipped** (11 of 40, such as Allergy / Immunology and Autopsy). There are too few notes to say anything about them.
- **At most 7 notes per specialty.** Specialties take turns, so the 29 eligible ones get 7 notes each (26 specialties) or 6 (3 specialties), which adds up to exactly 200.
- **No note twice.** MTSamples often files the same transcription under "Surgery" and under its own specialty, so a text already picked is skipped.

Some "specialties" in MTSamples are document types (Discharge Summary, Letters, SOAP / Chart / Progress Notes, Consult - History and Phy.). They are kept because real case files contain them too.

</details>

<details>
<summary><b>Privacy vs utility: redaction</b></summary>

General-purpose NER is not trained on clinical text. In its first version, the redaction step replaced drug names that it mistook for people, places or organizations (Coumadin, Crestor, Flomax and others). That hurt medication extraction for both the rules and the LLM. The fix keeps any span that scispaCy's `en_ner_bc5cdr_md` model tags as a drug or disease, and redacts organizations only when they look like a care site (hospital, clinic, radiology and so on).

Measured on 10 notes from 10 different specialties that have a MEDICATIONS section, with 41 drug names and 48 mentions (logged in the MLflow experiment `redaction`):

| Redaction setting | Drug mentions surviving | Identifiers leaked | Entities redacted (200 notes) |
|---|---|---|---|
| Before: spaCy + keyword filters | 58.3% (28/48) | 0 | 730 |
| + scispaCy drug/disease protection | 91.7% (44/48) | 0 | 556 |
| + organizations only if care site (final) | 100% (48/48) | 1 | 420 |

- **The drug reference list is not a set of hand labels.** It was built by the extraction rules from the MEDICATIONS sections of the *raw, unredacted* notes (independent of both NER models) and then checked by hand against each section: a non-drug word ("home", from "home O2") was removed, and three drugs the rules missed (Codeine in "Tylenol with Codeine", and two named inside sentences) were added ([eval/med_reference.json](eval/med_reference.json)).
- **Leak check.** After redaction, every remaining name, place, organization or date in those 10 notes was listed and judged by hand ([eval/leak_review.json](eval/leak_review.json)). The check has caught real problems twice. On an earlier, unstratified sample, it found 6 specific dates (such as `01/04/07`) and 1 facility name that got through every setting, which a regex pass for dates fixed. On this sample, it found a relative's first name, "Al", kept because scispaCy read it as the chemical symbol for aluminium. Medical spans shorter than 3 characters no longer protect anything. All numbers above are after both fixes.
- **The one remaining leak is a tradeoff.** In the final setting, a patient's former employer ("Pepsi-Cola driver") is kept, because organizations are redacted only when they look like a care site. HIPAA Safe Harbor counts employer names, so it is reported as a leak. Redacting all organizations removes it but costs 4 drug mentions (Decadron, Levsinex, Nicorette). The other candidates are ages under 90, durations, vital signs, drug names, abbreviations, a bare year (allowed by Safe Harbor) and the dataset's placeholders (Dr. X, Month DD).

</details>

<details>
<summary><b>Rules first, LLM second: honest cost numbers</b></summary>

| | Fields filled by rules | LLM calls saved |
|---|---|---|
| Header rules only | 31.1% | 0.5% (1 of 200 notes) |
| + scispaCy "no drug in note" gate | 36.4% | 5.0% (10 of 200 notes) |

The rules fill about a third of all fields, but they save few *whole* LLM calls, because almost every note is missing at least one field. Across 29 specialties, most notes do not follow the operative-report layout (PREOPERATIVE DIAGNOSIS, PROCEDURE, MEDICATIONS) the rules read. The bottlenecks are medications and body part, each left for the LLM in about 70% of notes (140 and 139 of 200). 49 notes have a medication header, but only 17 of them give a clean drug list. The gate marks medications as empty by rule when scispaCy finds no drug anywhere in the note. Even when a call is needed, the LLM is asked only for the missing fields.

**The accuracy cost.** On the 10 hand-labeled notes, rules + LLM scores 65% overall against 77% for the LLM alone. The differences come from a few notes:
- **Medications:** the rules read only the MEDICATIONS section, so drugs named elsewhere (given in the ER, in the history, in the allergies) are missed, and dose lines such as "1 p.o. b.i.d" get split off as extra entries.
- **Body part:** the rules look for an anatomy word in the procedure before the diagnosis, so a jaw-pain note became "nose" because the procedure was a nasal scope.
- **Procedure:** asked only for the missing fields, the LLM called a past circumcision and an IV saline drip "the procedure" (and "penis" the body part), where the full LLM-only call left them empty or got them right. Model runs vary, so some of this gap is noise at 10 notes.
- **Redaction:** in one note, the rules took the diagnosis straight from the IMPRESSION line, where "Hyperesthesia" had been redacted to `[LOCATION]` (see Limitations).

With only 5% of calls saved, the LLM alone is the better choice on this mixed sample. Rules first pays off on uniform, template-heavy documents (operative reports, where the header rules fill most fields), and the rules were left as they are instead of being tuned on the same 10 test notes.

</details>

<details>
<summary><b>Design decisions</b></summary>

**Chunking.** Each note is split into fixed windows of 500 tokens with 50 overlapping, counted with the embedding model's own tokenizer, so "500 tokens" means what the embedder sees. Alternatives were splitting on section headers (cleaner meaning, very uneven lengths) and recursive sentence splitting (fewer cut sentences, one more library). all-MiniLM-L6-v2 was trained on inputs of up to about 256 tokens and truncates there by default. Its limit is raised to 512 so whole 500-token chunks are embedded. Because 500 is past the training length, **the chunk-size experiment compares 250 vs 500** (instead of 300 vs 500): 250 fits inside what the model was trained on.

**Embedding model.** all-MiniLM-L6-v2: small (384 dimensions), fast on a laptop CPU, free, and the text never leaves the machine. A biomedical model (PubMedBERT-based) would know clinical vocabulary better. A hosted embedding API would likely rank better but sends text to a third party and costs per call.

**Vector store.** FAISS with exact inner-product search on normalized vectors (equal to cosine similarity). At a few hundred chunks, exact search takes about a millisecond, so an approximate index (HNSW, IVF) buys nothing. Chroma would add metadata filtering. pgvector would be the production choice, alongside the SQL data.

**Retrieval.** Dense top-k with k = 5: enough context for a one-note answer without flooding the prompt. Two next steps would help most. **Hybrid search** (BM25 plus dense): exact drug names and abbreviations are where embeddings blur. **Re-ranking** the top 20 with a cross-encoder: more precise ordering, at the cost of latency.

**LLM choice.** Claude Haiku 5.5 answers questions and extracts fields, at low effort. Both are short tasks grounded in text, it was accurate in testing, and it costs a fraction of larger models. Its output is graded by a **stronger judge, Claude Opus 5.5**. A judge that is the same model as, or weaker than, the one it grades tends to share its blind spots and to favor answers that read like its own. A stronger judge catches more real errors, and judging is a small number of calls, so the extra cost is small.

**Prompt.** The answer prompt says to use only the excerpts, cite every note_id used, reply exactly "not found in the notes" when the excerpts lack the answer, and never guess what a redaction tag hid. Excerpts are wrapped in tags carrying their note_id and specialty. The extraction prompt asks only for the missing fields and returns JSON, and the JSON is validated with Pydantic. Medication names the LLM returns are kept only if they appear in the note.

**Extraction rules.** Section headers (POSTOPERATIVE DIAGNOSIS, PROCEDURE, MEDICATIONS and their variants) fill fields first. **Diagnosis priority:** if a note has both, POSTOPERATIVE DIAGNOSIS wins because it is the final finding. Otherwise the order is PREOPERATIVE DIAGNOSIS, DIAGNOSIS, IMPRESSION, ASSESSMENT ("POSTOPERATIVE DIAGNOSIS: Same" falls through to the preoperative one). The hand labels follow the same rule. Section text that reads like prose or contains only redaction tags is rejected, so the LLM gets a chance to fill that field. Body part comes from an anatomy word list, including words that imply an organ (gastric → stomach, cholecystectomy → gallbladder).

**Evaluation metrics.**
- *Hit rate@5:* is the expected note among the top 5 retrieved? It is computed over answerable questions only: questions whose answer is in no note have no right note to find, and are graded on the answer alone. The dataset contains duplicate notes, so identical notes count as the same note.
- *Exact match:* does the reference answer appear, normalized, inside the generated answer? Strict, and it undercounts correct paraphrases.
- *LLM-as-judge:* Opus 5.5 decides if the answer contains the reference's key facts without contradicting it.
- *Extraction:* medications are scored by F1 over drug names, compared on the first word, lowercased (so "folic acid" matches "folic" and "Wellbutrin SR" matches "Wellbutrin"). Body part counts as correct on a normalized match, with the judge for different wording. Diagnosis and procedure are scored by the judge for matching clinical meaning.

**When fine-tuning would beat RAG.** RAG fits when the answer lives in specific documents that change, and a citation is needed. Fine-tuning fits when the task is a fixed *format or skill* applied to any text, such as always extracting the same fields in a house style or using a specialty's shorthand, and there are thousands of labeled examples. Here, a small fine-tuned extractor could replace the LLM fallback at high volume to cut cost and latency. Question answering over a changing set of notes should stay retrieval-based.

</details>

<details>
<summary><b>Limitations and privacy</b></summary>

- **Sample data only, not for clinical use.** MTSamples transcriptions are public examples, not patient records, and no output here should inform care.
- **Redaction can miss identifiers.** NER-based redaction is probabilistic. It was checked on 10 notes, not all 200. Allowlisting drug and disease spans trades a small risk (an identifier that is also a drug or disease name would be kept) for much better clinical utility. Real deployments need a dedicated de-identification system and human review.
- **Some clinical words are redacted as places.** spaCy's general model tags some capitalized clinical terms as locations, so they become `[LOCATION]`: for example Anesthesia, Septum, Oropharynx and Placenta, plus a few drugs scispaCy does not recognize (Flomax, Lanoxin). This removes a little information the diagnosis and body-part fields could use. Small numbers can also be read as dates: in a prostate biopsy note, the Gleason scores ("3 + 4 = 7") became "3 + 4 = [DATE]", so the grade is lost to both retrieval and the LLM. The drug survival check above covers only the 10 reference notes, so it does not catch these. The fix would be to apply the medical-term protection to location entities too, and to measure it the same way.
- **Sample coverage.** The 200 notes cover 29 specialties with 6 or 7 notes each, so per-specialty numbers rest on very few notes. 11 small specialties (under 20 notes, such as Allergy / Immunology, Rheumatology and Autopsy) are not represented at all. Results describe MTSamples' mix of specialties, not any real hospital's case mix.
- **Small evaluation sets.** 15 questions and 10 labeled notes give wide uncertainty: one question is about 7 percentage points and one field in one note is 10. The 100% hit rate does not mean retrieval is solved: the questions were written while reading the notes and name specific details (age, condition, drug), which makes the right note easy to find. Vaguer questions, or several similar notes, would test it harder.
- **Medication matching is loose by one word.** Comparing first words means "vitamin K" would match any extracted vitamin. It affects one drug in one labeled note.
- **Reference quality.** The redaction drug reference is rule-derived and hand-reviewed, not independent labels, and the LLM judge can make mistakes of its own.

</details>
