from rag_medquad.evaluation import evaluate_answer, tokenize_keywords


def test_tokenize_keywords_removes_stopwords():
    keywords = tokenize_keywords("What is the treatment for asthma?")
    assert "what" not in keywords
    assert "asthma" in keywords


def test_evaluate_answer_detects_retrieval_hit():
    retrieved_chunks = [
        {
            "doc_id": "doc1",
            "text": "Asthma treatment may include inhalers and avoiding triggers.",
        }
    ]

    result = evaluate_answer(
        question="What is asthma treatment?",
        expected_answer="Asthma treatment may include inhalers.",
        expected_doc_id="doc1",
        retrieved_chunks=retrieved_chunks,
        final_answer="Asthma treatment may include inhalers.",
    )

    assert result["retrieval_hit"] is True
    assert result["correct"] is True
