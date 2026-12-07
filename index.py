"""Embed chunks with all-MiniLM-L6-v2 and store them in a FAISS index on disk."""
import argparse
import pickle
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import DATA_DIR, EMBED_MODEL, read_jsonl

INDEX_DIR = Path("index")


@lru_cache(maxsize=1)
def get_embedder():
    model = SentenceTransformer(EMBED_MODEL)
    # MiniLM was trained on inputs of up to ~256 tokens and truncates there by
    # default. Its position embeddings go up to 512, so raise the limit to embed
    # whole 500-token chunks. The chunk-size experiment (250 vs 500) measures
    # whether going past the training length hurts retrieval.
    model.max_seq_length = 512
    return model


def embed(texts):
    # Normalized vectors make inner product equal to cosine similarity.
    return get_embedder().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)


def build_index(chunk_size=500):
    chunks = read_jsonl(DATA_DIR / f"chunks_{chunk_size}.jsonl")
    vectors = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search; fine for a few hundred chunks
    index.add(vectors)
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / f"chunks_{chunk_size}.faiss"))
    with open(INDEX_DIR / f"chunks_{chunk_size}.pkl", "wb") as f:
        pickle.dump(chunks, f)
    return index, chunks


@lru_cache(maxsize=4)
def load_index(chunk_size=500):
    index = faiss.read_index(str(INDEX_DIR / f"chunks_{chunk_size}.faiss"))
    with open(INDEX_DIR / f"chunks_{chunk_size}.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve(query, k=5, chunk_size=500):
    """Return the top-k chunks for a query, each with a similarity score."""
    index, chunks = load_index(chunk_size)
    scores, ids = index.search(embed([query]), k)
    return [dict(chunks[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=500)
    args = parser.parse_args()
    index, chunks = build_index(args.chunk_size)
    print(f"Indexed {index.ntotal} chunks (dim={index.d}) into {INDEX_DIR}/chunks_{args.chunk_size}.faiss")
    for hit in retrieve("What medications were tried for allergies?", chunk_size=args.chunk_size):
        print(f"  {hit['score']:.3f}  note {hit['note_id']}  {hit['medical_specialty']}")
