import textwrap
from typing import Any, Dict, List

import faiss
from sentence_transformers import SentenceTransformer

from rag_medquad.schemas import Chunk, RAGConfig


class FaissRAGSystem:
    """Simple Retrieval-Augmented Generation system using FAISS."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.embedding_model = SentenceTransformer(config.embedding_model_name)
        self.index = None
        self.chunks: List[Chunk] = []
        self.embeddings = None

    def _prepare_text_for_embedding(self, texts: List[str], is_query: bool) -> List[str]:
        """
        Add the recommended BGE query prefix for query embeddings.

        BGE models often perform better with this query instruction.
        """

        model_name = self.config.embedding_model_name.lower()

        if "bge" in model_name and is_query:
            return [
                "Represent this sentence for searching relevant passages: " + text
                for text in texts
            ]

        return texts

    def build_index(self, chunks: List[Chunk]) -> None:
        """Build the FAISS vector index from document chunks."""

        if not chunks:
            raise ValueError("No chunks provided. Prepare documents before building the index.")

        self.chunks = chunks

        texts = [chunk.text for chunk in chunks]
        prepared_texts = self._prepare_text_for_embedding(texts, is_query=False)

        embeddings = self.embedding_model.encode(
            prepared_texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = embeddings.astype("float32")
        self.embeddings = embeddings

        embedding_dim = embeddings.shape[1]

        # With normalized embeddings, inner product behaves like cosine similarity.
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(embeddings)

    def retrieve(self, question: str) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks for a question."""

        if self.index is None:
            raise ValueError("FAISS index has not been built yet.")

        prepared_question = self._prepare_text_for_embedding([question], is_query=True)

        query_embedding = self.embedding_model.encode(
            prepared_question,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, self.config.top_k)

        retrieved: List[Dict[str, Any]] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            chunk = self.chunks[idx]

            retrieved.append(
                {
                    "score": float(score),
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "text": chunk.text,
                }
            )

        return retrieved

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> str:
        """Build the final prompt for the LLM."""

        context_blocks = []

        for i, chunk in enumerate(retrieved_chunks, start=1):
            context_blocks.append(
                f"[Chunk {i} | Source: {chunk['title']} | Score: {chunk['score']:.3f}]\n"
                f"{chunk['text']}"
            )

        context = "\n\n".join(context_blocks)

        if self.config.prompt_style == "basic":
            prompt = f"""
            Answer the question using the context below.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        else:
            prompt = f"""
            You are a careful Retrieval-Augmented Generation assistant.

            Rules:
            1. Use only the provided context.
            2. Do not use outside medical knowledge.
            3. Do not invent medicines, dosage, diagnosis, appointment details, or personal advice.
            4. If the answer is not present in the context, say exactly:
               "I don't know based on the provided documents."
            5. Keep the answer concise.
            6. This is for educational explanation only, not medical advice.

            Context:
            {context}

            Question:
            {question}

            Final Answer:
            """

        return textwrap.dedent(prompt).strip()
