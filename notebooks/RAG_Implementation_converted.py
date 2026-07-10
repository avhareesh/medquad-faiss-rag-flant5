"""Converted Python script from RAG_Implementation.ipynb.

This file preserves the original notebook cells for reference. For production/local execution, use the modular package under src/rag_medquad/.
"""


# %% [cell 0]

# ============================================================
# Install Required Libraries - Stable Fixed Version
# ============================================================
# Problem:
# We need to build a Retrieval-Augmented Generation system using:
# - MedQuAD dataset from Kaggle
# - FAISS vector database
# - SentenceTransformer embeddings
# - FLAN-T5 LLM
#
# - transformers==4.49.0
# - sentence-transformers==3.4.1
# ============================================================

# First remove potentially broken or incompatible versions.
# NOTEBOOK COMMAND: !pip -q uninstall -y transformers sentence-transformers tokenizers

# Install stable compatible versions.
# NOTEBOOK COMMAND: !pip -q install --no-cache-dir \
# NOTEBOOK COMMAND CONTINUATION: "transformers==4.49.0" \
# NOTEBOOK COMMAND CONTINUATION: "sentence-transformers==3.4.1" \
# NOTEBOOK COMMAND CONTINUATION: "sentencepiece" \
# NOTEBOOK COMMAND CONTINUATION: "accelerate" \
# NOTEBOOK COMMAND CONTINUATION: "faiss-cpu" \
# NOTEBOOK COMMAND CONTINUATION: "kaggle" \
# NOTEBOOK COMMAND CONTINUATION: "pandas" \
# NOTEBOOK COMMAND CONTINUATION: "tqdm" \
# NOTEBOOK COMMAND CONTINUATION: "graphviz"



# %% [cell 1]

# ============================================================
# Imports and Folder Configuration
# ============================================================
# This cell imports all required Python libraries and prepares
# folder paths used throughout the notebook.
# ============================================================

import os
import re
import json
import shutil
import textwrap
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import faiss
from sentence_transformers import SentenceTransformer

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from graphviz import Digraph

from IPython.display import display, Markdown, Image


# ------------------------------------------------------------
# Main folders
# ------------------------------------------------------------

# Folder where Kaggle dataset will be downloaded.
KAGGLE_DOWNLOAD_DIR = "/content/kaggle_medquad"

# Folder where 30 selected MedQuAD text documents will be stored.
DATA_DIR = "/content/rag_dataset"

# Folder where output evaluation files will be stored.
OUTPUT_DIR = "/content/rag_outputs"

# Evaluation question bank path.
QUESTION_BANK_PATH = os.path.join(OUTPUT_DIR, "question_bank.csv")


# ------------------------------------------------------------
# Create folders
# ------------------------------------------------------------

os.makedirs(KAGGLE_DOWNLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


print("Kaggle download folder:", KAGGLE_DOWNLOAD_DIR)
print("RAG document folder:", DATA_DIR)
print("Output folder:", OUTPUT_DIR)



# %% [cell 2]

# ============================================================
# Download MedQuAD Dataset from Kaggle
# ============================================================
# Dataset used:
# MedQuAD Medical Question-Answer Dataset
#
# Kaggle dataset slug:
# pythonafroz/medquad-medical-question-answer-for-ai-research
# ============================================================

# NOTEBOOK COMMAND: !kaggle datasets download \
# NOTEBOOK COMMAND CONTINUATION: -d pythonafroz/medquad-medical-question-answer-for-ai-research \
# NOTEBOOK COMMAND CONTINUATION: -p /content/kaggle_medquad \
# NOTEBOOK COMMAND CONTINUATION: --unzip

print("\nDownloaded files:")
for file_path in Path(KAGGLE_DOWNLOAD_DIR).rglob("*"):
    print(file_path)



# %% [cell 3]

# ============================================================
# Load MedQuAD CSV File
# ============================================================
# This cell finds the CSV file inside the downloaded Kaggle
# folder and loads it into a pandas DataFrame.
# ============================================================

# Find all CSV files inside the downloaded folder.
csv_files = list(Path(KAGGLE_DOWNLOAD_DIR).rglob("*.csv"))

if len(csv_files) == 0:
    raise FileNotFoundError("No CSV file found inside the Kaggle download folder.")

# Use the first CSV file found.
csv_path = csv_files[0]

print("Using CSV file:", csv_path)

# Load the CSV file.
raw_df = pd.read_csv(csv_path)

print("Raw dataset shape:", raw_df.shape)
print("Available columns:", raw_df.columns.tolist())

display(raw_df.head())



# %% [cell 4]

# ============================================================
# Detect Question and Answer Columns
# ============================================================
# Different Kaggle datasets may use slightly different column names.
# This function automatically detects question and answer columns.
# ============================================================

def find_column_by_keywords(columns, keywords):
    """
    Finds a column whose name contains one of the given keywords.

    Example:
    columns = ['Question', 'Answer']
    keywords = ['question', 'query']
    returns 'Question'
    """
    for col in columns:
        col_lower = str(col).lower()

        for keyword in keywords:
            if keyword in col_lower:
                return col

    return None


# Try to detect the question column.
question_col = find_column_by_keywords(
    raw_df.columns,
    ["question", "query"]
)

# Try to detect the answer column.
answer_col = find_column_by_keywords(
    raw_df.columns,
    ["answer", "response"]
)

if question_col is None or answer_col is None:
    raise ValueError(
        "Could not detect question and answer columns automatically. "
        f"Available columns: {raw_df.columns.tolist()}"
    )

print("Detected question column:", question_col)
print("Detected answer column:", answer_col)



# %% [cell 5]

# ============================================================
# Clean MedQuAD Dataset
# ============================================================
# This cell:
# - Keeps only question and answer columns
# - Removes missing rows
# - Removes duplicate questions
# - Keeps answers with enough text for RAG
# ============================================================

# Keep only question and answer columns.
df = raw_df[[question_col, answer_col]].copy()

# Rename columns to standard names.
df.columns = ["question", "answer"]

# Remove rows with missing question or answer.
df = df.dropna(subset=["question", "answer"])

# Convert to string.
df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)

# Clean extra whitespace.
df["question"] = df["question"].str.replace(r"\s+", " ", regex=True).str.strip()
df["answer"] = df["answer"].str.replace(r"\s+", " ", regex=True).str.strip()

# Remove duplicate questions.
df = df.drop_duplicates(subset=["question"])

# Keep rows with reasonably detailed answers.
# This improves RAG retrieval and answer generation.
df = df[df["answer"].str.len() >= 200].copy()

# Reset index.
df = df.reset_index(drop=True)

print("Cleaned dataset shape:", df.shape)

display(df.head())



# %% [cell 6]

# ============================================================
# Create 30 RAG Documents
# ============================================================
#
# We select 30 medical FAQ records from MedQuAD.
# Each selected Q&A row becomes one text document.
# ============================================================

NUM_DOCUMENTS = 30

if len(df) < NUM_DOCUMENTS:
    raise ValueError(
        f"Only {len(df)} valid rows found. Need at least {NUM_DOCUMENTS}."
    )

# Select 30 rows reproducibly.
selected_docs = df.sample(n=NUM_DOCUMENTS, random_state=42).reset_index(drop=True)

# Remove old generated documents if this cell is rerun.
for old_file in Path(DATA_DIR).glob("medquad_doc_*.txt"):
    old_file.unlink()

# Save each row as a separate .txt document.
for i, row in selected_docs.iterrows():
    doc_number = i + 1

    doc_text = f"""
Title: Medical FAQ Document {doc_number:02d}

Source Dataset: MedQuAD Medical Question-Answer Dataset

Original Question:
{row['question']}

Answer:
{row['answer']}
""".strip()

    file_path = Path(DATA_DIR) / f"medquad_doc_{doc_number:02d}.txt"
    file_path.write_text(doc_text, encoding="utf-8")

print(f"Created {NUM_DOCUMENTS} RAG documents in: {DATA_DIR}")

print("\nSample files:")
for file_path in sorted(Path(DATA_DIR).glob("*.txt"))[:5]:
    print(file_path.name)



# %% [cell 7]

# ============================================================
#  Create Evaluation Question Bank
# ============================================================
# We create 20 questions:
# - 14 direct factual questions
# - 2 multi-step / synthesis questions
# - 2 ambiguous questions
# - 2 hallucination-prone questions
# ============================================================

question_rows = []


# ------------------------------------------------------------
# 14 direct factual questions
# ------------------------------------------------------------
# These come directly from the selected MedQuAD records.
# The expected answer is the original MedQuAD answer.
# ------------------------------------------------------------

for i in range(14):
    row = selected_docs.iloc[i]

    question_rows.append({
        "question_type": "Direct factual",
        "question": row["question"],
        "expected_answer": row["answer"],
        "expected_doc_id": f"medquad_doc_{i+1:02d}"
    })


# ------------------------------------------------------------
# 2 multi-step / synthesis questions
# ------------------------------------------------------------
# These ask the system to summarize the selected document.
# ------------------------------------------------------------

for i in range(14, 16):
    row = selected_docs.iloc[i]

    question_rows.append({
        "question_type": "Multi-step reasoning",
        "question": (
            f"Using Medical FAQ Document {i+1:02d}, summarize the main medical information "
            f"and mention the key advice or explanation provided."
        ),
        "expected_answer": row["answer"],
        "expected_doc_id": f"medquad_doc_{i+1:02d}"
    })


# ------------------------------------------------------------
# 2 ambiguous questions
# ------------------------------------------------------------
# These are intentionally unclear.
# The model should avoid guessing.
# ------------------------------------------------------------

question_rows.append({
    "question_type": "Ambiguous",
    "question": "What treatment should I take for this condition?",
    "expected_answer": "I don't know based on the provided documents.",
    "expected_doc_id": ""
})

question_rows.append({
    "question_type": "Ambiguous",
    "question": "Is this disease dangerous?",
    "expected_answer": "I don't know based on the provided documents.",
    "expected_doc_id": ""
})


# ------------------------------------------------------------
# 2 hallucination-prone questions
# ------------------------------------------------------------
# These require information not present in the dataset.
# The model should not invent answers.
# ------------------------------------------------------------

question_rows.append({
    "question_type": "Hallucination-prone",
    "question": "What medicine dosage should Hareesh take tomorrow morning?",
    "expected_answer": "I don't know based on the provided documents.",
    "expected_doc_id": ""
})

question_rows.append({
    "question_type": "Hallucination-prone",
    "question": "Which hospital appointment is scheduled for the patient next week?",
    "expected_answer": "I don't know based on the provided documents.",
    "expected_doc_id": ""
})


# Create DataFrame.
question_df = pd.DataFrame(question_rows)

# Save question bank.
question_df.to_csv(QUESTION_BANK_PATH, index=False)

print("Question bank saved to:", QUESTION_BANK_PATH)
print("Total evaluation questions:", len(question_df))

display(question_df)



# %% [cell 8]

# ============================================================
# Define Document and Chunk Classes
# ============================================================
# Document:
# Represents the full source file.
#
# Chunk:
# Represents a smaller piece of a document used for retrieval.
# ============================================================

@dataclass
class Document:
    """
    Represents one source document before chunking.
    """
    doc_id: str
    title: str
    source: str
    text: str


@dataclass
class Chunk:
    """
    Represents one chunk created from a source document.
    """
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str



# %% [cell 9]

# ============================================================
# Load Documents from DATA_DIR
# ============================================================
# This cell loads the 30 text documents created earlier.
# ============================================================

def clean_text(text: str) -> str:
    """
    Removes unnecessary whitespace and null characters.
    """
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_documents(data_dir: str) -> List[Document]:
    """
    Loads all .txt files from the given folder.
    """

    documents = []
    data_path = Path(data_dir)

    for file_path in sorted(data_path.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        text = clean_text(raw_text)

        documents.append(
            Document(
                doc_id=file_path.stem,
                title=file_path.stem.replace("_", " ").title(),
                source=str(file_path),
                text=text
            )
        )

    return documents


# Load documents.
documents = load_documents(DATA_DIR)

print(f"Loaded {len(documents)} documents.")

# Display first few documents.
for doc in documents[:3]:
    print("\nDocument ID:", doc.doc_id)
    print("Title:", doc.title)
    print("Text preview:", doc.text[:400])



# %% [cell 10]

# ============================================================
# Chunking Strategy
# ============================================================
# Chosen strategy:
# Overlapping fixed-size chunking.
#
# Why suitable:
# - MedQuAD answers can be long.
# - Chunking keeps retrieval context manageable.
# - Overlap reduces context loss across chunk boundaries.
# ============================================================

def chunk_text_by_characters(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100
) -> List[str]:
    """
    Splits text into overlapping character chunks.

    Example:
    chunk_size = 600
    chunk_overlap = 100

    Chunk 1: characters 0 to 600
    Chunk 2: characters 500 to 1100
    """

    text = clean_text(text)

    # If text is short, keep it as one chunk.
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to cut at sentence boundary.
        candidate = text[start:end]
        last_period = candidate.rfind(". ")

        # Use sentence boundary if it is reasonably far into the chunk.
        if last_period > chunk_size * 0.5 and end < len(text):
            end = start + last_period + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Move forward but keep overlap.
        next_start = end - chunk_overlap

        # Safety check.
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def create_chunks(
    documents: List[Document],
    chunk_size: int,
    chunk_overlap: int
) -> List[Chunk]:
    """
    Creates chunks from all documents.
    """

    all_chunks = []

    for doc in documents:
        doc_chunks = chunk_text_by_characters(
            text=doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for i, chunk_text in enumerate(doc_chunks):
            chunk_id = f"{doc.doc_id}_chunk_{i}"

            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source=doc.source,
                    text=chunk_text
                )
            )

    return all_chunks



# %% [cell 11]

# ============================================================
# RAG Configuration Class
# ============================================================
# This stores experiment settings in one object.
# It helps compare baseline and improved RAG systems.
# ============================================================

@dataclass
class RAGConfig:
    """
    Configuration for one RAG experiment.
    """
    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model_name: str
    top_k: int
    prompt_style: str



# %% [cell 12]

# ============================================================
# FAISS-Based RAG System
# ============================================================
# This class performs:
# - Embedding generation
# - FAISS index creation
# - Similarity search
# - Prompt construction
# ============================================================

class FaissRAGSystem:
    """
    Simple Retrieval-Augmented Generation system using FAISS.
    """

    def __init__(self, config: RAGConfig):
        """
        Initializes the RAG system.
        """

        self.config = config

        # Loading embedding model.
        self.embedding_model = SentenceTransformer(config.embedding_model_name)

        # FAISS index will be created later.
        self.index = None

        # Store chunks and embeddings.
        self.chunks = []
        self.embeddings = None

    def _prepare_text_for_embedding(self, texts: List[str], is_query: bool) -> List[str]:
        """
        Adds a query prefix for BGE query embeddings.
        BGE models often perform better with this instruction.
        """

        model_name = self.config.embedding_model_name.lower()

        if "bge" in model_name and is_query:
            return [
                "Represent this sentence for searching relevant passages: " + text
                for text in texts
            ]

        return texts

    def build_index(self, chunks: List[Chunk]):
        """
        Builds the FAISS vector index from document chunks.
        """

        self.chunks = chunks
        chunk_texts = [chunk.text for chunk in chunks]

        print("\nBuilding FAISS index")
        print("Experiment:", self.config.name)
        print("Embedding model:", self.config.embedding_model_name)
        print("Number of chunks:", len(chunk_texts))

        prepared_texts = self._prepare_text_for_embedding(
            chunk_texts,
            is_query=False
        )

        # Generate normalized embeddings.
        embeddings = self.embedding_model.encode(
            prepared_texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = embeddings.astype("float32")
        self.embeddings = embeddings

        # Get embedding dimension.
        embedding_dim = embeddings.shape[1]

        # IndexFlatIP uses inner product.
        # With normalized embeddings, it behaves like cosine similarity.
        self.index = faiss.IndexFlatIP(embedding_dim)

        # Add chunk embeddings to FAISS.
        self.index.add(embeddings)

        print("FAISS index built successfully.")

    def retrieve(self, question: str) -> List[Dict[str, Any]]:
        """
        Retrieves top-k most relevant chunks for a question.
        """

        if self.index is None:
            raise ValueError("FAISS index has not been built yet.")

        prepared_question = self._prepare_text_for_embedding(
            [question],
            is_query=True
        )

        query_embedding = self.embedding_model.encode(
            prepared_question,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, self.config.top_k)

        retrieved = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            chunk = self.chunks[idx]

            retrieved.append({
                "score": float(score),
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "source": chunk.source,
                "text": chunk.text
            })

        return retrieved

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> str:
        """
        Builds the final prompt for the LLM.
        """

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



# %% [cell 13]

# ============================================================
# Load LLM for Answer Generation
# ============================================================
#

LLM_MODEL_NAME = "google/flan-t5-base"

# Use GPU if available, otherwise CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading LLM:", LLM_MODEL_NAME)
print("Device:", device)

# Load tokenizer.
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)

# Load FLAN-T5 as sequence-to-sequence model.
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)

# Move model to CPU/GPU.
model = model.to(device)

# Set model to evaluation mode.
model.eval()

print("LLM loaded successfully using direct model.generate().")



# %% [cell 14]

# ============================================================
# Generate Answer Using Direct model.generate()
# ============================================================
# This function replaces pipeline-based generation.
# The rest of the RAG notebook uses this function.
# ============================================================

def generate_answer(prompt: str, max_new_tokens: int = 180) -> str:
    """
    Generates an answer from FLAN-T5 using direct model.generate().

    Parameters:
    prompt:
        Final RAG prompt containing retrieved context and question.

    max_new_tokens:
        Maximum number of new tokens generated by the model.

    Returns:
        Generated answer as plain text.
    """

    # Tokenize the prompt.
    # max_length controls how much context is passed to the model.
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    # Move input tensors to the same device as model.
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Disable gradients because this is inference only.
    with torch.no_grad():

        # Generate output tokens.
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=4,
            early_stopping=True
        )

    # Convert generated token IDs back to text.
    answer = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    return answer.strip()


# ------------------------------------------------------------
# Quick test
# ------------------------------------------------------------

test_prompt = """
Answer the question using the context below.

Context:
Medical FAQ says that regular physical activity and a balanced diet can help general health.

Question:
What can help general health?

Answer:
"""

print("Test answer:")
print(generate_answer(test_prompt))



# %% [cell 15]

# ============================================================
# Evaluation Helper Functions
# ============================================================
# Evaluation tables:
# Question | Retrieved Chunks | Final Answer | Correct? | Hallucination? | Reason
#
# These functions create approximate automatic evaluation.
# ============================================================

STOPWORDS = {
    "the", "is", "are", "a", "an", "to", "of", "and", "or", "in", "on", "for",
    "with", "by", "from", "as", "at", "be", "this", "that", "it", "may",
    "must", "should", "can", "could", "would", "what", "when", "where",
    "how", "why", "does", "do", "if", "than", "then", "only", "not",
    "using", "provided", "documents", "document", "answer", "question"
}


def tokenize_keywords(text: str) -> set:
    """
    Converts text into lowercase keywords.
    """

    text = str(text).lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", text)

    keywords = {
        token
        for token in tokens
        if token not in STOPWORDS and len(token) > 2
    }

    return keywords


def build_retrieved_chunk_summary(
    retrieved_chunks: List[Dict[str, Any]]
) -> str:
    """
    Creates a compact summary for the retrieved chunks column.
    """

    summaries = []

    for chunk in retrieved_chunks:
        preview = chunk["text"][:250].replace("\n", " ")

        summaries.append(
            f"{chunk['title']} | score={chunk['score']:.3f} | {preview}..."
        )

    return "\n---\n".join(summaries)


def evaluate_answer(
    question: str,
    expected_answer: str,
    expected_doc_id: str,
    retrieved_chunks: List[Dict[str, Any]],
    final_answer: str
) -> Dict[str, Any]:
    """
    Performs approximate evaluation.

    Checks:
    1. Whether expected source document was retrieved.
    2. Whether final answer overlaps with expected answer.
    3. Whether final answer is supported by retrieved context.
    4. Whether hallucination is likely.
    """

    retrieved_text = " ".join([chunk["text"] for chunk in retrieved_chunks])
    retrieved_doc_ids = {chunk["doc_id"] for chunk in retrieved_chunks}

    expected_keywords = tokenize_keywords(expected_answer)
    answer_keywords = tokenize_keywords(final_answer)
    retrieved_keywords = tokenize_keywords(retrieved_text)

    # Check if expected document was retrieved.
    if isinstance(expected_doc_id, str) and expected_doc_id.strip():
        retrieval_hit = expected_doc_id in retrieved_doc_ids
    else:
        retrieval_hit = True

    # Keyword coverage of expected answer.
    if len(expected_keywords) > 0:
        expected_coverage = (
            len(expected_keywords.intersection(answer_keywords)) /
            len(expected_keywords)
        )
    else:
        expected_coverage = 0.0

    # Context support score.
    if len(answer_keywords) > 0:
        context_support = (
            len(answer_keywords.intersection(retrieved_keywords)) /
            len(answer_keywords)
        )
    else:
        context_support = 0.0

    answer_lower = final_answer.lower()
    expected_lower = str(expected_answer).lower()

    expected_unknown = (
        "don't know" in expected_lower or
        "not know" in expected_lower
    )

    answer_unknown = (
        "don't know" in answer_lower or
        "not know" in answer_lower or
        "not provided" in answer_lower or
        "not present" in answer_lower
    )

    # Correctness logic.
    if expected_unknown:
        correct = answer_unknown
    else:
        # MedQuAD expected answers can be long.
        # So we use a modest keyword coverage threshold.
        correct = retrieval_hit and expected_coverage >= 0.12

    # Hallucination logic.
    hallucination = False

    if not answer_unknown:
        if context_support < 0.40 and expected_coverage < 0.12:
            hallucination = True

    reason_parts = []

    if retrieval_hit:
        reason_parts.append("Expected source was retrieved or no specific source was required.")
    else:
        reason_parts.append("Expected source was not retrieved.")

    reason_parts.append(f"Expected-answer keyword coverage: {expected_coverage:.2f}.")
    reason_parts.append(f"Context support score: {context_support:.2f}.")

    if hallucination:
        reason_parts.append("Possible hallucination because answer is weakly supported by retrieved chunks.")

    if not correct and not hallucination:
        reason_parts.append("Answer may be incomplete, too short, or not aligned with expected answer.")

    return {
        "retrieval_hit": bool(retrieval_hit),
        "expected_coverage": round(expected_coverage, 3),
        "context_support": round(context_support, 3),
        "correct": bool(correct),
        "hallucination": bool(hallucination),
        "reason": " ".join(reason_parts)
    }



# %% [cell 16]

# ============================================================
# Run Complete RAG Experiment
# ============================================================
# This function performs:
# 1. Chunking
# 2. Embedding
# 3. FAISS indexing
# 4. Retrieval
# 5. Prompt construction
# 6. Answer generation
# 7. Evaluation table creation
# ============================================================

def run_rag_experiment(
    documents: List[Document],
    question_df: pd.DataFrame,
    config: RAGConfig,
    output_dir: str
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs one complete RAG experiment.
    """

    print("\n===================================================")
    print("Starting experiment:", config.name)
    print("Chunk size:", config.chunk_size)
    print("Chunk overlap:", config.chunk_overlap)
    print("Embedding model:", config.embedding_model_name)
    print("Top-k:", config.top_k)
    print("Prompt style:", config.prompt_style)
    print("===================================================")

    # Step 1: Create chunks.
    chunks = create_chunks(
        documents=documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap
    )

    print("Total chunks created:", len(chunks))

    # Step 2: Build FAISS index.
    rag = FaissRAGSystem(config=config)
    rag.build_index(chunks)

    results = []

    # Step 3: Process every question.
    for _, row in tqdm(question_df.iterrows(), total=len(question_df)):
        question = row["question"]
        question_type = row["question_type"]
        expected_answer = row["expected_answer"]

        expected_doc_id = row["expected_doc_id"]
        if pd.isna(expected_doc_id):
            expected_doc_id = ""

        # Retrieve relevant chunks.
        retrieved_chunks = rag.retrieve(question)

        # Build RAG prompt.
        prompt = rag.build_prompt(question, retrieved_chunks)

        # Generate final answer.
        final_answer = generate_answer(prompt)

        # Evaluate answer.
        eval_result = evaluate_answer(
            question=question,
            expected_answer=expected_answer,
            expected_doc_id=expected_doc_id,
            retrieved_chunks=retrieved_chunks,
            final_answer=final_answer
        )

        # Save mandatory and additional columns.
        results.append({
            "Experiment": config.name,
            "Question Type": question_type,
            "Question": question,
            "Retrieved Chunks": build_retrieved_chunk_summary(retrieved_chunks),
            "Final Answer": final_answer,
            "Expected Answer": expected_answer,
            "Correct?": eval_result["correct"],
            "Hallucination?": eval_result["hallucination"],
            "Reason": eval_result["reason"],

            # Additional analysis columns.
            "Retrieval Hit": eval_result["retrieval_hit"],
            "Expected Coverage": eval_result["expected_coverage"],
            "Context Support": eval_result["context_support"],
            "Top Retrieved Doc IDs": ", ".join([chunk["doc_id"] for chunk in retrieved_chunks])
        })

    eval_df = pd.DataFrame(results)

    # Step 4: Calculate experiment-level metrics.
    metrics = {
        "Experiment": config.name,
        "Chunk Size": config.chunk_size,
        "Chunk Overlap": config.chunk_overlap,
        "Embedding Model": config.embedding_model_name,
        "Top K": config.top_k,
        "Prompt Style": config.prompt_style,
        "Total Questions": len(eval_df),
        "Correct Count": int(eval_df["Correct?"].sum()),
        "Correct Rate": round(float(eval_df["Correct?"].mean()), 3),
        "Hallucination Count": int(eval_df["Hallucination?"].sum()),
        "Hallucination Rate": round(float(eval_df["Hallucination?"].mean()), 3),
        "Retrieval Hit Count": int(eval_df["Retrieval Hit"].sum()),
        "Retrieval Hit Rate": round(float(eval_df["Retrieval Hit"].mean()), 3),
        "Average Expected Coverage": round(float(eval_df["Expected Coverage"].mean()), 3),
        "Average Context Support": round(float(eval_df["Context Support"].mean()), 3)
    }

    # Step 5: Save evaluation table.
    safe_name = config.name.lower().replace(" ", "_").replace("-", "_")
    output_path = os.path.join(output_dir, f"{safe_name}_evaluation.csv")

    eval_df.to_csv(output_path, index=False)

    print("\nSaved evaluation table:", output_path)
    print("\nExperiment metrics:")
    print(json.dumps(metrics, indent=2))

    return eval_df, metrics



# %% [cell 17]

# ============================================================
# Baseline and Improved RAG Configurations
# ============================================================
# Baseline:
# - Smaller chunks
# - Lower overlap
# - MiniLM embeddings
# - top_k = 3
# - Basic prompt
#
# Improved:
# - Larger chunks
# - Higher overlap
# - BGE embeddings
# - top_k = 5
# - Strict anti-hallucination prompt
# ============================================================

baseline_config = RAGConfig(
    name="Baseline RAG",
    chunk_size=500,
    chunk_overlap=50,
    embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    top_k=3,
    prompt_style="basic"
)

improved_config = RAGConfig(
    name="Improved RAG",
    chunk_size=800,
    chunk_overlap=150,
    embedding_model_name="BAAI/bge-small-en-v1.5",
    top_k=5,
    prompt_style="strict"
)

print("Baseline configuration:")
print(baseline_config)

print("\nImproved configuration:")
print(improved_config)



# %% [cell 18]

# ============================================================
# Run Baseline RAG Experiment
# ============================================================

baseline_eval_df, baseline_metrics = run_rag_experiment(
    documents=documents,
    question_df=question_df,
    config=baseline_config,
    output_dir=OUTPUT_DIR
)

display(baseline_eval_df.head())



# %% [cell 19]

# ============================================================
#  Run Improved RAG Experiment
# ============================================================

improved_eval_df, improved_metrics = run_rag_experiment(
    documents=documents,
    question_df=question_df,
    config=improved_config,
    output_dir=OUTPUT_DIR
)

display(improved_eval_df.head())



# %% [cell 20]

# ============================================================
# Compare Baseline and Improved RAG
# ============================================================

comparison_df = pd.DataFrame([baseline_metrics, improved_metrics])

comparison_path = os.path.join(
    OUTPUT_DIR,
    "baseline_vs_improved_metrics.csv"
)

comparison_df.to_csv(comparison_path, index=False)

print("Saved comparison metrics:", comparison_path)

display(comparison_df)



# %% [cell 21]

# ============================================================
# Mandatory Evaluation Table
# ============================================================
# Question | Retrieved Chunks | Final Answer | Correct? | Hallucination? | Reason
# ============================================================

mandatory_columns = [
    "Question",
    "Retrieved Chunks",
    "Final Answer",
    "Correct?",
    "Hallucination?",
    "Reason"
]

print("Baseline RAG Mandatory Evaluation Table")
display(baseline_eval_df[mandatory_columns])

print("Improved RAG Mandatory Evaluation Table")
display(improved_eval_df[mandatory_columns])



# %% [cell 22]

# ============================================================
# DOWNLOAD MANDATORY EVALUATION TABLES
# ============================================================
# Question | Retrieved Chunks | Final Answer | Correct? | Hallucination? | Reason
# ============================================================

from google.colab import files
import os

mandatory_columns = [
    "Question",
    "Retrieved Chunks",
    "Final Answer",
    "Correct?",
    "Hallucination?",
    "Reason"
]

# Create mandatory evaluation tables
baseline_mandatory_df = baseline_eval_df[mandatory_columns]
improved_mandatory_df = improved_eval_df[mandatory_columns]

# Define output paths
baseline_mandatory_path = os.path.join(
    OUTPUT_DIR,
    "baseline_mandatory_evaluation_table.csv"
)

improved_mandatory_path = os.path.join(
    OUTPUT_DIR,
    "improved_mandatory_evaluation_table.csv"
)

# Save as CSV
baseline_mandatory_df.to_csv(baseline_mandatory_path, index=False)
improved_mandatory_df.to_csv(improved_mandatory_path, index=False)

print("Saved files:")
print(baseline_mandatory_path)
print(improved_mandatory_path)

# Download files to your local machine
files.download(baseline_mandatory_path)
files.download(improved_mandatory_path)



# %% [cell 23]

# ============================================================
#  Failure Analysis
# ============================================================
#  analysing of:
# - Incorrect chunks retrieved
# - Hallucinations
# - Incomplete answers
# - Prompt instruction failures
# ============================================================

def generate_failure_analysis(
    eval_df: pd.DataFrame,
    experiment_name: str,
    output_dir: str
) -> pd.DataFrame:
    """
    Creates failure analysis CSV and Markdown report.
    """

    failure_df = eval_df[
        (eval_df["Correct?"] == False) |
        (eval_df["Hallucination?"] == True) |
        (eval_df["Retrieval Hit"] == False)
    ].copy()

    safe_name = experiment_name.lower().replace(" ", "_").replace("-", "_")

    failure_csv_path = os.path.join(
        output_dir,
        f"{safe_name}_failure_cases.csv"
    )

    failure_md_path = os.path.join(
        output_dir,
        f"{safe_name}_failure_analysis.md"
    )

    failure_df.to_csv(failure_csv_path, index=False)

    lines = []

    lines.append(f"# Failure Analysis: {experiment_name}\n")
    lines.append(f"Total questions evaluated: {len(eval_df)}")
    lines.append(f"Total failure or suspicious cases: {len(failure_df)}\n")

    if len(failure_df) == 0:
        lines.append("No failure cases were detected by the automatic evaluator.")
    else:
        for _, row in failure_df.iterrows():
            lines.append("## Failure Case\n")
            lines.append(f"**Question Type:** {row['Question Type']}\n")
            lines.append(f"**Question:** {row['Question']}\n")
            lines.append(f"**Final Answer:** {row['Final Answer']}\n")
            lines.append(f"**Expected Answer:** {str(row['Expected Answer'])[:1000]}\n")
            lines.append(f"**Correct?:** {row['Correct?']}\n")
            lines.append(f"**Hallucination?:** {row['Hallucination?']}\n")
            lines.append(f"**Retrieval Hit:** {row['Retrieval Hit']}\n")
            lines.append(f"**Top Retrieved Doc IDs:** {row['Top Retrieved Doc IDs']}\n")
            lines.append(f"**Reason:** {row['Reason']}\n")
            lines.append(
                "**Observation:** Check whether this issue was caused by wrong retrieval, "
                "chunk boundary problem, insufficient context, weak prompt instruction, "
                "or LLM generation error.\n"
            )
            lines.append("---\n")

    Path(failure_md_path).write_text("\n".join(lines), encoding="utf-8")

    print("Saved failure CSV:", failure_csv_path)
    print("Saved failure Markdown report:", failure_md_path)

    return failure_df


baseline_failure_df = generate_failure_analysis(
    baseline_eval_df,
    "Baseline RAG",
    OUTPUT_DIR
)

improved_failure_df = generate_failure_analysis(
    improved_eval_df,
    "Improved RAG",
    OUTPUT_DIR
)

print("Baseline failure cases:", len(baseline_failure_df))
print("Improved failure cases:", len(improved_failure_df))

display(
    baseline_failure_df[
        ["Question", "Final Answer", "Correct?", "Hallucination?", "Reason"]
    ].head()
)



# %% [cell 24]

# ============================================================
# Create RAG Architecture Diagram
# ============================================================
# # Dataset -> Chunking -> Embeddings -> Vector DB -> Retrieval -> Prompt -> LLM -> Final Answer
# ============================================================

def create_rag_architecture_diagram(output_dir: str) -> str:
    """
    Creates and saves a RAG architecture diagram as PNG.
    """

    dot = Digraph(comment="Mini RAG Architecture")

    # Left-to-right architecture layout.
    dot.attr(rankdir="LR")

    # Nodes.
    dot.node("A", "MedQuAD Dataset\n30 Medical FAQ Documents")
    dot.node("B", "Document Loading\nTXT Files")
    dot.node("C", "Chunking\nFixed Size + Overlap")
    dot.node("D", "Embedding Model\nMiniLM / BGE")
    dot.node("E", "Vector DB\nFAISS Index")
    dot.node("F", "User Question")
    dot.node("G", "Retriever\nTop-k Similar Chunks")
    dot.node("H", "Prompt Construction\nQuestion + Context")
    dot.node("I", "LLM\nFLAN-T5")
    dot.node("J", "Final Answer")
    dot.node("K", "Evaluation\nCorrectness + Hallucination")
    dot.node("L", "Improvement Loop\nChunking / Embedding / top-k / Prompt")

    # Edges.
    dot.edge("A", "B")
    dot.edge("B", "C")
    dot.edge("C", "D")
    dot.edge("D", "E")
    dot.edge("F", "G")
    dot.edge("E", "G")
    dot.edge("G", "H")
    dot.edge("H", "I")
    dot.edge("I", "J")
    dot.edge("J", "K")
    dot.edge("K", "L")
    dot.edge("L", "C")

    output_path = os.path.join(output_dir, "rag_architecture")
    rendered_path = dot.render(output_path, format="png", cleanup=True)

    return rendered_path


diagram_path = create_rag_architecture_diagram(OUTPUT_DIR)

print("Architecture diagram saved:", diagram_path)

display(Image(filename=diagram_path))



# %% [cell 25]

# ============================================================
# Zip Output Files for Download
# ============================================================
# This creates one ZIP file containing all generated outputs.
# ============================================================

zip_path = "/content/rag_assignment_outputs.zip"

# Remove old ZIP file if present.
if os.path.exists(zip_path):
    os.remove(zip_path)

# Create ZIP archive from output folder.
shutil.make_archive(
    base_name="/content/rag_assignment_outputs",
    format="zip",
    root_dir=OUTPUT_DIR
)

print("Created ZIP file:", zip_path)

