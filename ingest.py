"""Load, clean, redact and chunk the clinical notes.

Outputs (in data/, which is gitignored):
  notes.jsonl            one redacted note per line
  chunks_<size>.jsonl    token-based chunks with note_id and medical_specialty
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from redact import redact_many

DATA_DIR = Path("data")
RAW_CSV = DATA_DIR / "mtsamples.csv"
NOTES_PATH = DATA_DIR / "notes.jsonl"
N_NOTES = 200
SEED = 42
MIN_PER_SPECIALTY = 20   # skip specialties with fewer notes than this in the full dataset
MAX_PER_SPECIALTY = 7    # cap per specialty, so no specialty dominates (29 x 7 >= 200)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def clean(text):
    """Fix the dataset's formatting quirks and normalize whitespace."""
    text = re.sub(r":\s*,", ":", text)    # "DIAGNOSIS:, Foo" -> "DIAGNOSIS: Foo"
    text = re.sub(r"\.\s*,", ". ", text)  # stray ".," separators between sections
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def stratified_sample(df, n=N_NOTES, seed=SEED, min_per=MIN_PER_SPECIALTY, max_per=MAX_PER_SPECIALTY):
    """Up to max_per random notes from each specialty with at least min_per notes, n in total.

    MTSamples files many notes twice (under "Surgery" and under their own specialty), so a
    transcription already picked is skipped. Specialties take turns, so if the caps add up to
    more than n, every specialty keeps max_per or max_per - 1 notes.
    """
    counts = df["medical_specialty"].value_counts()
    eligible = sorted(counts[counts >= min_per].index)
    queues = {s: df[df["medical_specialty"] == s].sample(frac=1, random_state=seed) for s in eligible}
    picked, seen = [], set()
    for round_ in range(max_per):
        for s in eligible:
            queue = queues[s]
            while len(queue) and queue.iloc[0]["transcription"] in seen:
                queue = queue.iloc[1:]
            if len(queue) and len(picked) < n:
                picked.append(queue.iloc[0])
                seen.add(queue.iloc[0]["transcription"])
                queue = queue.iloc[1:]
            queues[s] = queue
    return pd.DataFrame(picked).sort_values("note_id")


def load_notes(n=N_NOTES):
    df = pd.read_csv(RAW_CSV)
    df = df[df["transcription"].notna() & (df["transcription"].str.strip() != "")]
    df = df.rename(columns={"Unnamed: 0": "note_id"})
    df["medical_specialty"] = df["medical_specialty"].str.strip()
    df = stratified_sample(df, n)
    df["text"] = df["transcription"].map(clean)
    return df[["note_id", "medical_specialty", "sample_name", "text"]].reset_index(drop=True)


@lru_cache(maxsize=1)
def get_tokenizer():
    # Count tokens with the embedding model's own tokenizer, so "500 tokens"
    # means the same thing the embedder sees.
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(EMBED_MODEL)


def chunk_text(text, size=500, overlap=50, tokenizer=None):
    """Split text into windows of `size` tokens, each overlapping the previous by `overlap`.

    Returns the original character spans, so chunks are readable text rather
    than detokenized word pieces.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    tok = tokenizer or get_tokenizer()
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True,
                  verbose=False)["offset_mapping"]
    if not offsets:
        return []
    chunks, start, step = [], 0, size - overlap
    while True:
        end = min(start + size, len(offsets))
        chunks.append(text[offsets[start][0]:offsets[end - 1][1]])
        if end == len(offsets):
            break
        start += step
    return chunks


def build_chunks(notes, size, overlap):
    tok = get_tokenizer()
    rows = []
    for note in notes:
        for i, chunk in enumerate(chunk_text(note["text"], size, overlap, tok)):
            rows.append({
                "chunk_id": f"{note['note_id']}_{i}",
                "note_id": note["note_id"],
                "medical_specialty": note["medical_specialty"],
                "text": chunk,
            })
    return rows


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_redacted_notes():
    """Return the cleaned, redacted notes, redacting and caching them on first use."""
    if NOTES_PATH.exists():
        return read_jsonl(NOTES_PATH)
    df = load_notes()
    redacted, counts = redact_many(df["text"].tolist())
    df["text"] = redacted
    notes = df.to_dict("records")
    write_jsonl(notes, NOTES_PATH)
    (DATA_DIR / "redaction_stats.json").write_text(json.dumps(dict(counts)))
    print(f"Redacted {sum(counts.values())} entities across {len(notes)} notes: {dict(counts)}")
    return notes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    notes = load_redacted_notes()
    chunks = build_chunks(notes, args.chunk_size, args.overlap)
    out = DATA_DIR / f"chunks_{args.chunk_size}.jsonl"
    write_jsonl(chunks, out)
    print(f"Wrote {len(chunks)} chunks (size={args.chunk_size}, overlap={args.overlap}) to {out}")


if __name__ == "__main__":
    main()
