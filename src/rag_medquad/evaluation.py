import re
from typing import Any, Dict, List

STOPWORDS = {
    "the", "is", "are", "a", "an", "to", "of", "and", "or", "in", "on", "for",
    "with", "by", "from", "as", "at", "be", "this", "that", "it", "may",
    "must", "should", "can", "could", "would", "what", "when", "where",
    "how", "why", "does", "do", "if", "than", "then", "only", "not",
    "using", "provided", "documents", "document", "answer", "question",
}


def tokenize_keywords(text: str) -> set:
    """Convert text into lowercase keywords."""

    text = str(text).lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", text)

    return {
        token
        for token in tokens
        if token not in STOPWORDS and len(token) > 2
    }


def build_retrieved_chunk_summary(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Create a compact summary for the retrieved chunks column."""

    summaries = []

    for chunk in retrieved_chunks:
        preview = chunk["text"][:250].replace("\n", " ")
        summaries.append(f"{chunk['title']} | score={chunk['score']:.3f} | {preview}...")

    return "\n---\n".join(summaries)


def evaluate_answer(
    question: str,
    expected_answer: str,
    expected_doc_id: str,
    retrieved_chunks: List[Dict[str, Any]],
    final_answer: str,
) -> Dict[str, Any]:
    """
    Perform approximate automatic evaluation.

    Checks:
    - Whether the expected source document was retrieved
    - Whether the final answer overlaps with the expected answer
    - Whether the answer is supported by retrieved context
    - Whether hallucination is likely
    """

    retrieved_text = " ".join([chunk["text"] for chunk in retrieved_chunks])
    retrieved_doc_ids = {chunk["doc_id"] for chunk in retrieved_chunks}

    expected_keywords = tokenize_keywords(expected_answer)
    answer_keywords = tokenize_keywords(final_answer)
    retrieved_keywords = tokenize_keywords(retrieved_text)

    if isinstance(expected_doc_id, str) and expected_doc_id.strip():
        retrieval_hit = expected_doc_id in retrieved_doc_ids
    else:
        retrieval_hit = True

    if expected_keywords:
        expected_coverage = len(expected_keywords.intersection(answer_keywords)) / len(expected_keywords)
    else:
        expected_coverage = 0.0

    if answer_keywords:
        context_support = len(answer_keywords.intersection(retrieved_keywords)) / len(answer_keywords)
    else:
        context_support = 0.0

    answer_lower = final_answer.lower()
    expected_lower = str(expected_answer).lower()

    expected_unknown = "don't know" in expected_lower or "not know" in expected_lower

    answer_unknown = (
        "don't know" in answer_lower
        or "not know" in answer_lower
        or "not provided" in answer_lower
        or "not present" in answer_lower
    )

    if expected_unknown:
        correct = answer_unknown
    else:
        correct = retrieval_hit and expected_coverage >= 0.12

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
        "reason": " ".join(reason_parts),
    }
