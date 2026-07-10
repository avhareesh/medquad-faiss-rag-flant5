# MedQuAD RAG System with FAISS and FLAN-T5

This project converts the original `RAG_Implementation.ipynb` notebook into a GitHub-ready Python package.

It builds a Retrieval-Augmented Generation pipeline using:

- **MedQuAD medical question-answer dataset** from Kaggle
- **Document chunking** with overlap
- **SentenceTransformer embeddings**
- **FAISS vector search**
- **FLAN-T5** for local answer generation
- **Baseline vs improved RAG experiments**
- **Automatic evaluation table**
- **Failure analysis reports**
- **Architecture diagram generation**

> This project is for educational RAG experimentation only. It is not medical advice.

---

## Project Structure

```text
rag_medquad_github_package/
├── src/
│   └── rag_medquad/
│       ├── __init__.py
│       ├── settings.py
│       ├── schemas.py
│       ├── data_preparation.py
│       ├── chunking.py
│       ├── rag_system.py
│       ├── llm.py
│       ├── evaluation.py
│       ├── reports.py
│       ├── run_experiment.py
│       └── ask.py
├── notebooks/
│   ├── RAG_Implementation.ipynb
│   └── RAG_Implementation_converted.py
├── docs/
│   └── ARCHITECTURE.md
├── tests/
├── data/
│   ├── kaggle_medquad/
│   └── rag_dataset/
├── outputs/
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── GITHUB_UPLOAD_STEPS.md
```

---

## 1. Create and Activate Virtual Environment

### Windows PowerShell

```powershell
cd C:\projects\rag_medquad_github_package
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Windows CMD

```cmd
cd C:\projects\rag_medquad_github_package
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

The first run downloads Hugging Face models such as `google/flan-t5-base`, `sentence-transformers/all-MiniLM-L6-v2`, and `BAAI/bge-small-en-v1.5`.

---

## 3. Configure Kaggle Access

This project downloads the MedQuAD dataset from Kaggle.

Recommended Python version: **Python 3.11**. Some ML libraries such as FAISS and Torch may not install cleanly on Python 3.13.

Create a Kaggle API token from your Kaggle account:

1. Open Kaggle.
2. Go to **Account**.
3. Select **Create New API Token**.
4. Download `kaggle.json`.

Place the file here on Windows:

```text
C:\Users\<your-user-name>\.kaggle\kaggle.json
```

Or set environment variables:

```powershell
$env:KAGGLE_USERNAME="your_kaggle_username"
$env:KAGGLE_KEY="your_kaggle_api_key"
```

---

## 4. Run the Full RAG Experiment

```bash
python -m rag_medquad.run_experiment --mode both
```

This will:

1. Download the MedQuAD Kaggle dataset
2. Clean question-answer records
3. Create 30 local RAG documents
4. Create a 20-question evaluation bank
5. Run baseline RAG
6. Run improved RAG
7. Save evaluation CSV files
8. Save failure analysis reports
9. Generate the architecture diagram

---

## 5. Run a Quick Test

To run fewer questions for faster testing:

```bash
python -m rag_medquad.run_experiment --mode baseline --max-questions 3
```

---

## 6. Ask a Question Interactively

After preparing the dataset, run:

```bash
python -m rag_medquad.ask "What are the symptoms mentioned in the documents?"
```

The command builds the FAISS index from the local documents and generates an answer using the retrieved context.

---

## 7. Output Files

Generated files are saved in:

```text
outputs/
```

Typical outputs:

```text
baseline_rag_evaluation.csv
improved_rag_evaluation.csv
baseline_vs_improved_metrics.csv
baseline_mandatory_evaluation_table.csv
improved_mandatory_evaluation_table.csv
baseline_rag_failure_cases.csv
improved_rag_failure_cases.csv
baseline_rag_failure_analysis.md
improved_rag_failure_analysis.md
rag_architecture.png
```

---

## 8. GitHub Notes

Do not commit generated datasets, model files, virtual environments, or output files. These are already excluded in `.gitignore`.

Recommended GitHub repository name:

```text
medquad-faiss-rag-flant5
```

Recommended short description:

```text
A local Retrieval-Augmented Generation pipeline using MedQuAD, SentenceTransformer embeddings, FAISS retrieval, FLAN-T5 generation, and baseline-vs-improved RAG evaluation.
```
