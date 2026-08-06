# 🚀 Smart Patent Analyzer

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Machine Learning](https://img.shields.io/badge/AI-Machine_Learning-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Active-success)

An intelligent, full-stack Streamlit application designed for enterprise-grade patent extraction, analysis, and metadata logging. This tool automates the extraction of invention data from documents (`.docx`, `.pptx`, `.pdf`), classifies patent domains via Machine Learning & TF-IDF keyword heuristics, optionally reformulates related patent abstracts using LLMs, and builds detailed, downloadable Word reports.

## ✨ Features
- **Intelligent Parsing:** Extract titles, inventors, problem descriptions, and core concepts directly from raw documents.
- **Hybrid Classification Engine:** Accurately assigns IPC/CPC domains combining offline ML prediction with TF-IDF keyword extraction via Espacenet/Patentscope APIs.
- **LLM Abstract Reformulation:** Powered by Groq to natively process and rewrite complex similar-patent abstracts.
- **Local SQLite Integration:** Securely saves processed patent metadata entirely offline using `sqlite3` without exposing data to external storage.
- **Automated Word Reports:** Generates standardized `.docx` summary documents utilizing a local `template.docx`.
- **Concurrent & Secure:** Safely processes files via unique temporary handling, allowing multiple simultaneous analyses without collisions.

---

## 🛠 Prerequisites

Make sure you have Python 3.9+ installed.

### Virtual Environment Setup
It is strongly recommended to use a virtual environment so you don't conflict with your global Python packages.

```bash
# 1. Create a virtual environment
python3 -m venv venv

# 2. Activate the virtual environment
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate   # On Windows

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Running the App

After your dependencies are installed and your virtual environment is active, start the app with:

```bash
streamlit run app.py
```

The app will load in your default web browser at `http://localhost:8501`.

---

## 🔑 Groq Configuration (Optional)

If you plan to use the "similar patents abstract reformulation" feature, you will need a Groq API Key.

**Option 1: Export as an environment variable (Mac/Linux)**
```bash
export GROQ_API_KEY="your_api_key_here"
streamlit run app.py
```

**Option 2: Use Streamlit Secrets**
Create a folder named `.streamlit` in the project root, then create a file called `secrets.toml` inside it:
```toml
GROQ_API_KEY = "your_api_key_here"
```
*(Note: `.streamlit/secrets.toml` is ignored by Git, so your key remains safe).*

---

## 📁 Repository Structure

- `app.py` - The modular, concurrency-safe Streamlit entrypoint.
- `classification.py` - Houses the ML, TF-IDF, and web-scraping classification logic.
- `extraction.py` - Handles `.docx`, `.pptx`, and `.pdf` text extraction & NLP cleaning.
- `database.py` - Manages local `patents.db` SQLite transactions.
- `predictor.py` - Machine Learning fallback prediction module.
- `report.py` - Handles generation of the final `template.docx` report.
- `template.docx` - Essential template file used to stamp outgoing Word reports.
- `requirements.txt` - Complete list of required pip packages.

---

## 🛑 Important Notes
- Keep `template.docx` in the root of your project directory; otherwise, the report generator will fail.
- NLTK datasets (used for tokenization) download silently the first time the app is run.
- When saving to the database, a local `patents.db` file will automatically be created in the root folder.
