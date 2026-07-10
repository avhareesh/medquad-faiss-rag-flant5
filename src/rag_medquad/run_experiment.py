import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from tqdm.auto import tqdm

from rag_medquad.chunking import create_chunks
from rag_medquad.data_preparation import (
    clean_medquad_dataframe,
    create_question_bank,
    create_rag_documents,
    download_kaggle_dataset,
    find_first_csv,
    load_documents,
    load_raw_medquad_csv,
)
from rag_medquad.evaluation import (
    build_retrieved_chunk_summary,
    evaluate_answer,
)
from rag_medquad.llm import LocalFlanT5Generator
from rag_medquad.rag_system import FaissRAGSystem
from rag_medquad.reports import (
    create_rag_architecture_diagram,
    generate_failure_analysis,
    save_mandatory_evaluation_table,
)
from rag_medquad.schemas import Document, RAGConfig
from rag_medquad.settings import (
    DEFAULT_KAGGLE_DATASET,
    DEFAULT_LLM_MODEL,
    RAGPaths,
)


def get_baseline_config() -> RAGConfig:
    return RAGConfig(
        name="Baseline RAG",
        chunk_size=500,
        chunk_overlap=50,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        top_k=3,
        prompt_style="basic",
    )


def get_improved_config() -> RAGConfig:
    return RAGConfig(
        name="Improved RAG",
        chunk_size=800,
        chunk_overlap=150,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        top_k=5,
        prompt_style="strict",
    )


def run_rag_experiment(
    documents: List[Document],
    question_df: pd.DataFrame,
    config: RAGConfig,
    output_dir: Path,
    generator: LocalFlanT5Generator,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run one complete RAG experiment."""

    print("\n===================================================")
    print("Starting experiment:", config.name)
    print("Chunk size:", config.chunk_size)
    print("Chunk overlap:", config.chunk_overlap)
    print("Embedding model:", config.embedding_model_name)
    print("Top-k:", config.top_k)
    print("Prompt style:", config.prompt_style)
    print("===================================================")

    chunks = create_chunks(
        documents=documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    print("Total chunks created:", len(chunks))

    rag = FaissRAGSystem(config=config)
    rag.build_index(chunks)

    results = []

    for _, row in tqdm(question_df.iterrows(), total=len(question_df)):
        question = row["question"]
        question_type = row["question_type"]
        expected_answer = row["expected_answer"]

        expected_doc_id = row["expected_doc_id"]
        if pd.isna(expected_doc_id):
            expected_doc_id = ""

        retrieved_chunks = rag.retrieve(question)
        prompt = rag.build_prompt(question, retrieved_chunks)
        final_answer = generator.generate(prompt)

        eval_result = evaluate_answer(
            question=question,
            expected_answer=expected_answer,
            expected_doc_id=expected_doc_id,
            retrieved_chunks=retrieved_chunks,
            final_answer=final_answer,
        )

        results.append(
            {
                "Experiment": config.name,
                "Question Type": question_type,
                "Question": question,
                "Retrieved Chunks": build_retrieved_chunk_summary(retrieved_chunks),
                "Final Answer": final_answer,
                "Expected Answer": expected_answer,
                "Correct?": eval_result["correct"],
                "Hallucination?": eval_result["hallucination"],
                "Reason": eval_result["reason"],
                "Retrieval Hit": eval_result["retrieval_hit"],
                "Expected Coverage": eval_result["expected_coverage"],
                "Context Support": eval_result["context_support"],
                "Top Retrieved Doc IDs": ", ".join([chunk["doc_id"] for chunk in retrieved_chunks]),
            }
        )

    eval_df = pd.DataFrame(results)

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
        "Average Context Support": round(float(eval_df["Context Support"].mean()), 3),
    }

    safe_name = config.name.lower().replace(" ", "_").replace("-", "_")
    output_path = output_dir / f"{safe_name}_evaluation.csv"
    eval_df.to_csv(output_path, index=False)

    mandatory_path = save_mandatory_evaluation_table(eval_df, config.name, output_dir)
    failure_df = generate_failure_analysis(eval_df, config.name, output_dir)

    print("\nSaved evaluation table:", output_path)
    print("Saved mandatory evaluation table:", mandatory_path)
    print("Failure cases:", len(failure_df))
    print("\nExperiment metrics:")
    print(json.dumps(metrics, indent=2))

    return eval_df, metrics


def prepare_dataset(
    paths: RAGPaths,
    dataset_slug: str,
    num_documents: int,
    skip_download: bool,
) -> pd.DataFrame:
    """Download/clean the dataset and create local TXT documents and question bank."""

    paths.create_dirs()

    if skip_download:
        print("Skipping Kaggle download because --skip-download was supplied.")
    else:
        print(f"Downloading Kaggle dataset: {dataset_slug}")
        download_kaggle_dataset(dataset_slug, paths.kaggle_download_dir)

    csv_path = find_first_csv(paths.kaggle_download_dir)
    print("Using CSV file:", csv_path)

    raw_df = load_raw_medquad_csv(csv_path)
    print("Raw dataset shape:", raw_df.shape)

    clean_df = clean_medquad_dataframe(raw_df)
    print("Cleaned dataset shape:", clean_df.shape)

    selected_docs = create_rag_documents(
        df=clean_df,
        data_dir=paths.data_dir,
        num_documents=num_documents,
        random_state=42,
    )
    print(f"Created {num_documents} RAG documents in: {paths.data_dir}")

    question_df = create_question_bank(selected_docs, paths.question_bank_path)
    print("Question bank saved to:", paths.question_bank_path)
    print("Total evaluation questions:", len(question_df))

    return question_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MedQuAD FAISS RAG experiments.")

    parser.add_argument(
        "--mode",
        choices=["baseline", "improved", "both"],
        default="both",
        help="Which experiment configuration to run.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Kaggle download and reuse an existing CSV under data/kaggle_medquad.",
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_KAGGLE_DATASET,
        help="Kaggle dataset slug.",
    )
    parser.add_argument(
        "--num-documents",
        type=int,
        default=30,
        help="Number of MedQuAD records to convert into local TXT documents.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optional limit for quick test runs.",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help="Hugging Face seq2seq model for answer generation.",
    )

    args = parser.parse_args()

    paths = RAGPaths()
    paths.create_dirs()

    question_df = prepare_dataset(
        paths=paths,
        dataset_slug=args.dataset_slug,
        num_documents=args.num_documents,
        skip_download=args.skip_download,
    )

    if args.max_questions is not None:
        question_df = question_df.head(args.max_questions).copy()
        print(f"Using first {len(question_df)} questions for quick run.")

    documents = load_documents(paths.data_dir)
    if not documents:
        raise RuntimeError(f"No TXT documents found in {paths.data_dir}")

    generator = LocalFlanT5Generator(model_name=args.llm_model)

    configs = []
    if args.mode in ("baseline", "both"):
        configs.append(get_baseline_config())
    if args.mode in ("improved", "both"):
        configs.append(get_improved_config())

    metrics = []

    for config in configs:
        _, experiment_metrics = run_rag_experiment(
            documents=documents,
            question_df=question_df,
            config=config,
            output_dir=paths.output_dir,
            generator=generator,
        )
        metrics.append(experiment_metrics)

    comparison_df = pd.DataFrame(metrics)
    comparison_path = paths.output_dir / "baseline_vs_improved_metrics.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print("Saved comparison metrics:", comparison_path)

    diagram_path = create_rag_architecture_diagram(paths.output_dir)
    if diagram_path:
        print("Architecture diagram saved:", diagram_path)

    print("\nDone. Output files are available in:", paths.output_dir)


if __name__ == "__main__":
    main()
