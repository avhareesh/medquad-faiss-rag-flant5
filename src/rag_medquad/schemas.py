from dataclasses import dataclass


@dataclass
class Document:
    """Represents one source document before chunking."""

    doc_id: str
    title: str
    source: str
    text: str


@dataclass
class Chunk:
    """Represents one chunk created from a source document."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str


@dataclass
class RAGConfig:
    """Configuration for one RAG experiment."""

    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model_name: str
    top_k: int
    prompt_style: str
