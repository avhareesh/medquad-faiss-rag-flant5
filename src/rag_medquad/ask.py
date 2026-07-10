import argparse

from rag_medquad.chunking import create_chunks
from rag_medquad.data_preparation import load_documents
from rag_medquad.llm import LocalFlanT5Generator
from rag_medquad.rag_system import FaissRAGSystem
from rag_medquad.run_experiment import get_improved_config
from rag_medquad.settings import DEFAULT_LLM_MODEL, RAGPaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the local MedQuAD RAG index.")
    parser.add_argument("question", help="Question to ask.")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="Hugging Face seq2seq model.")
    args = parser.parse_args()

    paths = RAGPaths()
    documents = load_documents(paths.data_dir)

    if not documents:
        raise RuntimeError(
            f"No documents found in {paths.data_dir}. Run "
            "`python -m rag_medquad.run_experiment --mode baseline --max-questions 1` first."
        )

    config = get_improved_config()
    chunks = create_chunks(documents, config.chunk_size, config.chunk_overlap)

    rag = FaissRAGSystem(config)
    rag.build_index(chunks)

    retrieved_chunks = rag.retrieve(args.question)
    prompt = rag.build_prompt(args.question, retrieved_chunks)

    generator = LocalFlanT5Generator(model_name=args.llm_model)
    answer = generator.generate(prompt)

    print("\nQuestion:")
    print(args.question)

    print("\nAnswer:")
    print(answer)

    print("\nTop retrieved chunks:")
    for chunk in retrieved_chunks:
        print(f"- {chunk['doc_id']} | {chunk['title']} | score={chunk['score']:.3f}")


if __name__ == "__main__":
    main()
