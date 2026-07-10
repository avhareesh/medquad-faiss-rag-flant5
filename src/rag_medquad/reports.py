from pathlib import Path
from typing import Optional

import pandas as pd


def safe_experiment_name(experiment_name: str) -> str:
    """Convert experiment name to a file-safe name."""

    return experiment_name.lower().replace(" ", "_").replace("-", "_")


def save_mandatory_evaluation_table(
    eval_df: pd.DataFrame,
    experiment_name: str,
    output_dir: Path,
) -> Path:
    """Save the mandatory evaluation table as CSV."""

    mandatory_columns = [
        "Question",
        "Retrieved Chunks",
        "Final Answer",
        "Correct?",
        "Hallucination?",
        "Reason",
    ]

    safe_name = safe_experiment_name(experiment_name)
    output_path = output_dir / f"{safe_name}_mandatory_evaluation_table.csv"

    eval_df[mandatory_columns].to_csv(output_path, index=False)
    return output_path


def generate_failure_analysis(
    eval_df: pd.DataFrame,
    experiment_name: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Create failure analysis CSV and Markdown report."""

    failure_df = eval_df[
        (eval_df["Correct?"] == False)
        | (eval_df["Hallucination?"] == True)
        | (eval_df["Retrieval Hit"] == False)
    ].copy()

    safe_name = safe_experiment_name(experiment_name)

    failure_csv_path = output_dir / f"{safe_name}_failure_cases.csv"
    failure_md_path = output_dir / f"{safe_name}_failure_analysis.md"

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

    failure_md_path.write_text("\n".join(lines), encoding="utf-8")

    return failure_df


def create_rag_architecture_diagram(output_dir: Path) -> Optional[Path]:
    """
    Create and save a RAG architecture diagram as PNG.

    Requires the Graphviz Python package and the Graphviz system executable.
    If Graphviz is not installed at OS level, the function returns None.
    """

    try:
        from graphviz import Digraph
    except ImportError:
        print("Graphviz Python package is not installed. Skipping diagram generation.")
        return None

    dot = Digraph(comment="Mini RAG Architecture")
    dot.attr(rankdir="LR")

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

    output_path = output_dir / "rag_architecture"

    try:
        rendered_path = dot.render(str(output_path), format="png", cleanup=True)
    except Exception as exc:
        print(f"Could not render Graphviz diagram: {exc}")
        return None

    return Path(rendered_path)
