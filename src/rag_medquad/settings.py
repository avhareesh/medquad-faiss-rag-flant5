from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KAGGLE_DATASET = "pythonafroz/medquad-medical-question-answer-for-ai-research"
DEFAULT_LLM_MODEL = "google/flan-t5-base"


@dataclass(frozen=True)
class RAGPaths:
    """Filesystem paths used by the RAG pipeline."""

    project_root: Path = PROJECT_ROOT
    kaggle_download_dir: Path = PROJECT_ROOT / "data" / "kaggle_medquad"
    data_dir: Path = PROJECT_ROOT / "data" / "rag_dataset"
    output_dir: Path = PROJECT_ROOT / "outputs"

    @property
    def question_bank_path(self) -> Path:
        return self.output_dir / "question_bank.csv"

    def create_dirs(self) -> None:
        self.kaggle_download_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
