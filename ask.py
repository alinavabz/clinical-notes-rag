"""Answer a question about the notes: retrieve top-k chunks, then ask the LLM.

Usage: python ask.py "What antibiotic was the patient given?"
"""
import argparse

from index import retrieve
from llm import complete

NOT_FOUND = "not found in the notes"

SYSTEM = f"""You answer questions about clinical notes using only the excerpts provided.

Rules:
- Use only information in the excerpts. Do not use outside medical knowledge to fill gaps.
- Cite the note_id of every excerpt you rely on, like [note 12].
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}".
- Be brief: one to three sentences.
- Tags like [PERSON] or [DATE] are redacted identifiers; do not guess what they were."""


def build_context(hits):
    return "\n\n".join(
        f"<excerpt note_id=\"{h['note_id']}\" specialty=\"{h['medical_specialty']}\">\n{h['text']}\n</excerpt>"
        for h in hits
    )


def answer(question, k=5, chunk_size=500):
    hits = retrieve(question, k=k, chunk_size=chunk_size)
    user = f"{build_context(hits)}\n\nQuestion: {question}"
    return {
        "answer": complete(SYSTEM, user, max_tokens=1000),
        "retrieved_note_ids": [h["note_id"] for h in hits],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=500)
    args = parser.parse_args()
    result = answer(args.question, args.k, args.chunk_size)
    print(result["answer"])
    print(f"\nRetrieved notes: {result['retrieved_note_ids']}")
