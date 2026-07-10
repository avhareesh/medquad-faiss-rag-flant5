# Step-by-Step GitHub Upload Guide

This guide assumes your project folder is:

```text
C:\projects\rag_medquad_github_package
```

Change the path if you keep the project somewhere else.

---

## Step 1: Extract the ZIP Package

Extract the generated ZIP file to:

```text
C:\projects\rag_medquad_github_package
```

Open PowerShell:

```powershell
cd C:\projects\rag_medquad_github_package
```

---

## Step 2: Verify the Project Files

Run:

```powershell
dir
```

You should see files like:

```text
README.md
requirements.txt
pyproject.toml
src
tests
docs
notebooks
```

---

## Step 3: Create a Virtual Environment

Use Python 3.11 if possible because FAISS, Torch, and SentenceTransformer wheels are usually more stable on Python 3.10/3.11 than Python 3.13.

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

---

## Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 5: Configure Kaggle

Place `kaggle.json` in:

```text
C:\Users\<your-user-name>\.kaggle\kaggle.json
```

Or temporarily set environment variables:

```powershell
$env:KAGGLE_USERNAME="your_kaggle_username"
$env:KAGGLE_KEY="your_kaggle_api_key"
```

---

## Step 6: Run a Quick Local Test

```powershell
python -m rag_medquad.run_experiment --mode baseline --max-questions 3
```

If this works, run the full experiment:

```powershell
python -m rag_medquad.run_experiment --mode both
```

---

## Step 7: Initialize Git

```powershell
git init
git status
```

---

## Step 8: Add Files

```powershell
git add .
git status
```

Check that `data/`, `outputs/`, `.venv/`, and model cache files are not staged. They are excluded by `.gitignore`.

---

## Step 9: Commit the Code

```powershell
git commit -m "Initial commit: MedQuAD FAISS RAG project"
```

---

## Step 10: Create a New GitHub Repository

In GitHub:

1. Click **New repository**.
2. Repository name: `medquad-faiss-rag-flant5`
3. Description: `MedQuAD RAG pipeline using FAISS, SentenceTransformers, and FLAN-T5`
4. Keep it Public or Private.
5. Do not add README, .gitignore, or license because this package already has those files.
6. Click **Create repository**.

---

## Step 11: Connect Local Project to GitHub

Replace `<your-github-username>` with your GitHub username:

```powershell
git branch -M main
git remote add origin https://github.com/<your-github-username>/medquad-faiss-rag-flant5.git
git push -u origin main
```

---

## Step 12: Future Code Updates

After making changes:

```powershell
git status
git add .
git commit -m "Update RAG project"
git push
```

---

## Optional: If Remote Already Exists

Check remotes:

```powershell
git remote -v
```

Change remote URL:

```powershell
git remote set-url origin https://github.com/<your-github-username>/medquad-faiss-rag-flant5.git
```

Push again:

```powershell
git push -u origin main
```
