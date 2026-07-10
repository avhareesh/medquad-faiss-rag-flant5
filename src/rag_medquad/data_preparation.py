import re
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from rag_medquad.schemas import Document


def clean_text(text: str) -> str:
    """Remove unnecessary whitespace and null characters."""

    text = str(text).replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_column_by_keywords(columns: Iterable[str], keywords: Iterable[str]) -> Optional[str]:
    """Find a column whose name contains one of the given keywords."""

    for col in columns:
        col_lower = str(col).lower()
        for keyword in keywords:
            if keyword in col_lower:
                return col
    return None


def download_kaggle_dataset(dataset_slug: str, download_dir: Path) -> None:
    """
    Download and unzip a Kaggle dataset using the Kaggle CLI.

    The user must configure Kaggle credentials through either:
    - ~/.kaggle/kaggle.json
    - KAGGLE_USERNAME and KAGGLE_KEY environment variables
    """

    download_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(download_dir),
        "--unzip",
    ]

    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The Kaggle CLI is not available. Install dependencies with "
            "`pip install -r requirements.txt` and configure Kaggle credentials."
        ) from exc


def find_first_csv(folder: Path) -> Path:
    """Find the first CSV file inside the downloaded dataset folder."""

    csv_files = sorted(folder.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found inside: {folder}")
    return csv_files[0]


def load_raw_medquad_csv(csv_path: Path) -> pd.DataFrame:
    """Load the raw MedQuAD CSV file."""

    return pd.read_csv(csv_path)


def clean_medquad_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the MedQuAD data.

    Steps:
    - Detect question and answer columns
    - Keep only those columns
    - Drop missing rows
    - Normalize whitespace
    - Remove duplicate questions
    - Keep rows with detailed answers
    """

    question_col = find_column_by_keywords(raw_df.columns, ["question", "query"])
    answer_col = find_column_by_keywords(raw_df.columns, ["answer", "response"])

    if question_col is None or answer_col is None:
        raise ValueError(
            "Could not detect question and answer columns automatically. "
            f"Available columns: {raw_df.columns.tolist()}"
        )

    df = raw_df[[question_col, answer_col]].copy()
    df.columns = ["question", "answer"]

    df = df.dropna(subset=["question", "answer"])
    df["question"] = df["question"].astype(str).map(clean_text)
    df["answer"] = df["answer"].astype(str).map(clean_text)

    df = df.drop_duplicates(subset=["question"])
    df = df[df["answer"].str.len() >= 200].copy()
    df = df.reset_index(drop=True)

    return df


def create_rag_documents(
    df: pd.DataFrame,
    data_dir: Path,
    num_documents: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Select rows from the cleaned dataframe and save each Q&A record as a TXT document.
    """

    if len(df) < num_documents:
        raise ValueError(f"Only {len(df)} valid rows found. Need at least {num_documents}.")

    data_dir.mkdir(parents=True, exist_ok=True)

    for old_file in data_dir.glob("medquad_doc_*.txt"):
        old_file.unlink()

    selected_docs = df.sample(n=num_documents, random_state=random_state).reset_index(drop=True)

    for i, row in selected_docs.iterrows():
        doc_number = i + 1

        doc_text = f"""
Title: Medical FAQ Document {doc_number:02d}

Source Dataset: MedQuAD Medical Question-Answer Dataset

Original Question:
{row["question"]}

Answer:
{row["answer"]}
""".strip()

        file_path = data_dir / f"medquad_doc_{doc_number:02d}.txt"
        file_path.write_text(doc_text, encoding="utf-8")

    return selected_docs


def create_question_bank(selected_docs: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """
    Create the evaluation question bank.

    The question bank contains:
    - 14 direct factual questions
    - 2 multi-step synthesis questions
    - 2 ambiguous questions
    - 2 hallucination-prone questions
    """

    question_rows = []

    for i in range(14):
        row = selected_docs.iloc[i]
        question_rows.append(
            {
                "question_type": "Direct factual",
                "question": row["question"],
                "expected_answer": row["answer"],
                "expected_doc_id": f"medquad_doc_{i + 1:02d}",
            }
        )

    for i in range(14, 16):
        row = selected_docs.iloc[i]
        question_rows.append(
            {
                "question_type": "Multi-step reasoning",
                "question": (
                    f"Using Medical FAQ Document {i + 1:02d}, summarize the main medical "
                    f"information and mention the key advice or explanation provided."
                ),
                "expected_answer": row["answer"],
                "expected_doc_id": f"medquad_doc_{i + 1:02d}",
            }
        )

    question_rows.append(
        {
            "question_type": "Ambiguous",
            "question": "What treatment should I take for this condition?",
            "expected_answer": "I don't know based on the provided documents.",
            "expected_doc_id": "",
        }
    )

    question_rows.append(
        {
            "question_type": "Ambiguous",
            "question": "Is this disease dangerous?",
            "expected_answer": "I don't know based on the provided documents.",
            "expected_doc_id": "",
        }
    )

    question_rows.append(
        {
            "question_type": "Hallucination-prone",
            "question": "What medicine dosage should Hareesh take tomorrow morning?",
            "expected_answer": "I don't know based on the provided documents.",
            "expected_doc_id": "",
        }
    )

    question_rows.append(
        {
            "question_type": "Hallucination-prone",
            "question": "Which hospital appointment is scheduled for the patient next week?",
            "expected_answer": "I don't know based on the provided documents.",
            "expected_doc_id": "",
        }
    )

    question_df = pd.DataFrame(question_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    question_df.to_csv(output_path, index=False)

    return question_df


def load_documents(data_dir: Path) -> List[Document]:
    """Load all TXT documents from a folder."""

    documents: List[Document] = []

    for file_path in sorted(data_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        text = clean_text(raw_text)

        documents.append(
            Document(
                doc_id=file_path.stem,
                title=file_path.stem.replace("_", " ").title(),
                source=str(file_path),
                text=text,
            )
        )

    return documents
