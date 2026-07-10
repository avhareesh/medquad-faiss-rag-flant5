from typing import List

from rag_medquad.data_preparation import clean_text
from rag_medquad.schemas import Chunk, Document


def chunk_text_by_characters(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> List[str]:
    """
    Split text into overlapping character chunks.

    The function tries to cut at sentence boundaries when possible.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text = clean_text(text)

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        candidate = text[start:end]
        last_period = candidate.rfind(". ")

        if last_period > chunk_size * 0.5 and end < len(text):
            end = start + last_period + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = end - chunk_overlap

        if next_start <= start:
            next_start = start + chunk_size

        start = next_start

    return chunks


def create_chunks(
    documents: List[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> List[Chunk]:
    """Create chunks for all documents."""

    all_chunks: List[Chunk] = []

    for doc in documents:
        chunk_texts = chunk_text_by_characters(
            text=doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for idx, chunk_text in enumerate(chunk_texts, start=1):
            all_chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{idx:03d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source=doc.source,
                    text=chunk_text,
                )
            )

    return all_chunks
