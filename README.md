# 🚀 Smart Patent Analyzer

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Machine Learning](https://img.shields.io/badge/AI-Machine_Learning-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Active-success)

An intelligent, full-stack Streamlit application designed for enterprise-grade patent extraction, analysis, and metadata logging. 

## Data platform extensions

- [Offline batch classification and Flask API](DATA_PLATFORMS.md)
- [PySpark patent classification and output parity benchmark](SPARK_PIPELINE.md)
- [IPC ranking experiments on public patents](IPC_RANKING.md)
- [PatentSBERTa and TF-IDF automotive routing evaluation](experiments/patent_transformer/top3_replay.md)
- [Annual IPC trends with Hadoop, HDFS, YARN, and MapReduce](hadoop-patent-analytics/README.md)

## 💡 Why this project?
Patent assessment is often manual and time-consuming. This project automates extraction, classification, summarization, and report generation to accelerate engineering review workflows while keeping classification available offline.

## 🏛 Architecture

```mermaid
graph TD
    A[Patent DOCX/PDF] -->|Upload| B(Document Parser)
    B -->|Raw Text| C(Metadata Extraction)
    C -->|Cleaned Concepts| D(ML Classifier)
    C -->|Prior Art| E(LLM Abstract Rewriter)
    D --> F{SQLite Database}
    E --> F
    F --> G[Generated Word Report]
```

### Technical Stack
- **Frontend**: Streamlit
- **Document Parser**: `python-docx`, `PyMuPDF`
- **Metadata Extraction**: Regex + NLP
- **ML Classifier**: TF-IDF + Logistic Regression
- **LLM Engine**: Groq API
- **Storage**: SQLite

*A lightweight TF-IDF + Logistic Regression classifier was intentionally chosen to provide deterministic offline predictions without requiring internet connectivity.*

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

```text
smart-patent/
├── app.py                  # The modular, concurrency-safe Streamlit entrypoint
├── src/                    # Domain-driven modules
│   ├── classification/     # ML logic, offline predictors, and web-scraping heuristics
│   ├── extraction/         # DOCX/PPTX/PDF parsing and NLP text cleaning
│   ├── reporting/          # Logic for stamping and generating the template.docx
│   └── database/           # SQLite transaction and connection management
├── models/                 # Cached ML models (e.g. ipc_model.pkl via LFS/HF)
├── data/                   # Optional raw data assets
├── docs/                   # Documentation and architectural diagrams
├── assets/                 # Static assets (images, stylesheets)
├── tests/                  # Unit and integration tests
├── template.docx           # Essential template file used to stamp outgoing Word reports
└── requirements.txt        # Complete list of required pip packages
```

---

## 🛑 Important Notes
- Keep `template.docx` in the root of your project directory; otherwise, the report generator will fail.
- NLTK datasets (used for tokenization) download silently the first time the app is run.
- When saving to the database, a local `patents.db` file will automatically be created in the root folder.

## Independent data platforms extension

The [batch classification API, evaluation results and reproduction commands](DATA_PLATFORMS.md) extend the public project after the internship.
