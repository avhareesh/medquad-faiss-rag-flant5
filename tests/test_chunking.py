from rag_medquad.chunking import chunk_text_by_characters, create_chunks
from rag_medquad.schemas import Document


def test_chunk_text_by_characters_creates_overlap_chunks():
    text = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."
    chunks = chunk_text_by_characters(text, chunk_size=30, chunk_overlap=5)

    assert len(chunks) >= 2
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_create_chunks_adds_document_metadata():
    docs = [
        Document(
            doc_id="doc1",
            title="Test Document",
            source="memory",
            text="This is a test document. It has enough text to create chunks.",
        )
    ]

    chunks = create_chunks(docs, chunk_size=30, chunk_overlap=5)

    assert chunks[0].doc_id == "doc1"
    assert chunks[0].title == "Test Document"
    assert chunks[0].chunk_id.startswith("doc1_chunk_")
