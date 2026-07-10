# RAG Architecture

## Pipeline

```mermaid
flowchart LR
    A[MedQuAD Dataset] --> B[Download from Kaggle]
    B --> C[Clean Q&A Records]
    C --> D[Create 30 TXT Documents]
    D --> E[Chunking with Overlap]
    E --> F[SentenceTransformer Embeddings]
    F --> G[FAISS Vector Index]
    H[User / Evaluation Question] --> I[Retriever Top-k Search]
    G --> I
    I --> J[Prompt Construction]
    J --> K[FLAN-T5 LLM]
    K --> L[Final Answer]
    L --> M[Evaluation]
    M --> N[Failure Analysis]
```

## Components

| Component | Purpose |
|---|---|
| MedQuAD dataset | Source medical FAQ question-answer records |
| Data preparation | Cleans records and creates local text documents |
| Chunking | Splits long documents into overlapping context windows |
| Embedding model | Converts chunks and user questions into vector representations |
| FAISS | Performs fast vector similarity search |
| Prompt builder | Combines retrieved chunks and the user question |
| FLAN-T5 | Generates final answer using retrieved context |
| Evaluator | Checks retrieval hit, expected-answer keyword coverage, context support, and hallucination risk |
| Failure analysis | Creates CSV and Markdown reports for weak cases |

## Baseline vs Improved Configuration

| Setting | Baseline | Improved |
|---|---|---|
| Chunk size | 500 | 800 |
| Chunk overlap | 50 | 150 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `BAAI/bge-small-en-v1.5` |
| Top-k | 3 | 5 |
| Prompt style | Basic | Strict anti-hallucination prompt |
