import pytest

from ingest import chunk_text, clean, get_tokenizer

TEXT = " ".join(f"word{i}" for i in range(400))


def n_tokens(text):
    return len(get_tokenizer()(text, add_special_tokens=False)["input_ids"])


def test_chunks_respect_size():
    chunks = chunk_text(TEXT, size=100, overlap=10)
    assert len(chunks) > 1
    assert all(n_tokens(c) <= 100 for c in chunks)


def test_chunks_overlap_and_cover_the_text():
    chunks = chunk_text(TEXT, size=100, overlap=20)
    assert chunks[0].startswith("word0")
    assert chunks[-1].endswith("word399")
    # the start of each chunk repeats the end of the previous one
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.split()[0] in prev


def test_short_text_is_one_chunk():
    assert chunk_text("Short note.", size=500, overlap=50) == ["Short note."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("", size=500, overlap=50) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text(TEXT, size=50, overlap=50)


def test_clean_fixes_dataset_quirks():
    assert clean("DIAGNOSIS:,  Lumbar   strain.,PLAN:, Rest.") == "DIAGNOSIS: Lumbar strain. PLAN: Rest."
