# Smart Patent data platforms extension

This independent post-internship extension adds two entry points to the public Smart Patent project. A consumer can submit English patent abstracts through an HTTP API or process a JSON Lines file locally. Both use the application's existing offline TF-IDF ranking method. All development and evaluation inputs came from public IPC definitions, a pinned public patent shard, or synthetic test fixtures.

## What the repository already demonstrated

The public main branch at `4ca01a0` contains the Streamlit application. The experiment branch at `862466b` descends from that revision and adds model evaluations. The extension starts from the latter so the experiment history and artifacts remain available. These commits establish the public code baseline. They do not establish employment dates or who implemented each feature during the internship. Attribute the internship responsibilities from Alaa's own records and list this extension separately under independent projects.

| IBM competency | Evidence before this extension | What this work adds or leaves open |
|---|---|---|
| Application and API development | Streamlit document upload, extraction from DOCX/PPTX/PDF with python-docx, python-pptx and pdfplumber, report generation, and outbound HTTP calls. The primary suggestion path queries Espacenet and Patentscope, then uses keyword rules, a trained predictor fallback, or a fixed default. The local IPC comparison runs separately. | An inbound Flask endpoint with a bounded request schema and a real localhost HTTP smoke check. The API only runs the offline index and requires no credentials. |
| Open-source NLP | NLTK preprocessing, scikit-learn TF-IDF similarity, and a training script using SGD with log loss. The separate research branch evaluates PatentSBERTa, SVMs and lexical features. | A reusable sparse index for English abstract retrieval. Existing Streamlit translation and thesaurus expansion stay in the UI path. A labeled public sample measures this API's narrower task. |
| Analytics and statistics | pandas and NumPy, SciPy sparse operations, scikit-learn metrics, class balancing, validation selection, confusion matrices and family-aware split manifests. | Automated checks on stored scores and split IDs. The API benchmark records raw times, versions and input hashes. |
| Data pipelines | WIPO text-to-CSV conversion, model training, optional SQLite upserts, and a document-to-Word workflow. Experiment scripts stream selected Parquet columns, filter records, and group related patents before splitting. | A bounded-memory JSON Lines job validates each batch and atomically replaces the destination only after the input succeeds. A retry produces the same ordered results. |
| Big data processing | Public Parquet shards and PyArrow record batches in experiment scripts. Inspection of both branch trees found no Spark, Hadoop, HDFS or MapReduce job. | The new job runs on one machine. The 256-record timing sample provides a baseline for a later partitioned run. |
| Testing and maintenance | Archived experiment reports and inline assertions. Neither inspected branch had a tracked application test suite or CI workflow. GitHub reported zero Actions runs at inspection. | Twelve passing automated tests, public-data parity checks, and a reproducible benchmark. CI is still a follow-up. |

The original local retrieval code looked for `src/classification/classes/ipc_definitions.csv`. The committed file is `classes/ipc_definitions.csv` and has 80,594 rows covering 80,005 distinct code strings. The parent revision returned no local matches for “battery” at its default path. With the CSV supplied explicitly, its output on all 256 benchmark abstracts agreed with the new index, including code order. The extension also repairs the section-description paths and the CSV fallback column. The UI's initial page rendered in Streamlit AppTest with background NLTK downloads suppressed. The full document-upload, external web search, Groq and Word-report paths were outside this run.

A separate issue remains in the supervised fallback. The trainer writes `models/ipc_model.pkl` at the repository root, while the predictor looks under `src/classification/models/` and can download a model. That artifact and its end-to-end performance were not verified here.

## Archived classification metrics

The values below were recalculated locally from saved confusion matrices or predictions. The historical training jobs were not rerun. Macro F1 gives each of the eight labels equal weight. The cohorts and label definitions differ across rows.

| Evaluation | Holdout | Accuracy | Macro F1 | Recalculation evidence |
|---|---:|---:|---:|---|
| Primary IPC section A–H, original final candidate | 830 | 67.95% | 0.6568 | `local-final.json`, confusion matrix |
| Primary IPC section A–H, combined model on a new cohort | 4,878 | 69.97% | 0.6133 | `comparison.json` and `local-comparison.json`, confusion matrices |
| Same combined model on the title-screened automotive subset | 180 | 64.44% | 0.3937 | `automotive.json`, case-level predictions. Subset of the previous row. |
| Eight IPC-derived automotive routing groups, validation-selected balanced strategy | 91 | 75.82% | 0.7365 | `automotive8.json`, manifest and predictions |
| Expanded eight-group automotive routing, validation-selected mixture | 256 | 80.47% | 0.7904 | `next8.json`, 206 correct. Manifest and predictions, with no cross-split publication or family IDs. |

The expanded run used 6,861 training and 166 development records. Its categories assume an in-scope automotive patent and use the primary IPC symbol as a proxy for routing. Historical scores do not evaluate the Streamlit application's main-group classifier or the new API. The frozen local and Codespaces validation artifacts are development results.

[Public application baseline](https://github.com/AlaaBelga/smart-patent/tree/4ca01a0308a661b9039ae04098004d1e0861a3a0) · [Archived experiment evidence](https://github.com/AlaaBelga/smart-patent/tree/862466b9bec40dbd6120b5e4d72b82ae924911db/experiments/patent_transformer/results)

## Run the extension

Use Python 3.12 from the repository root. The recorded run used Python 3.12.3 on macOS arm64. These commands install the extension and benchmark dependencies in an isolated environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt pyarrow==24.0.0
python -m unittest discover -s tests -v
python -m flask --app src.classification.api:create_app run --host 127.0.0.1 --port 5050
```

Submit one or more records from another terminal.

```sh
curl -sS http://127.0.0.1:5050/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"id":"demo","text":"battery charging"}]}'
```

The smoke request returned HTTP 200 with codes `B60L 53/00`, `H02J 7/00`, `H01M 50/00`, and `G01R 31/00`. Ranked suggestions can include a subclass when the matching definition is a subclass header. A query with no qualifying match produces an empty list. A batch allows 1–64 records, a nonblank string ID of up to 128 characters and nonblank English text of up to 8,192 characters. The HTTP body limit is 2 MiB. Invalid JSON or fields produce 400, an oversized body 413 and an unsupported media type 415. Repeated IDs are retained in input order. The offline endpoint does not save or translate submitted text.

For files, supply one UTF-8 JSON object with `id` and `text` per line. The output contains one object with `id` and `codes` per input line. A failed job leaves a prior destination intact. Concurrent successful jobs targeting one path use last-completed replacement.

```sh
python -m src.classification.batch input.jsonl output.jsonl --batch-size 64
```

## Reproduce the measurements

Use the first public shard from the same pinned Google Patents preview as the archived experiment. The scripts verify its SHA-256 against the repository's historical artifact. They select the first 256 distinct publication IDs with an eligible English abstract in file order. PyArrow reads only the needed columns. No company files, credentials, remote model calls or model downloads are required.

```sh
curl -fLsS -o publications000000000000.parquet \
  https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/resolve/deff048976080397c8770a1ce3324425540f3bdd/publications000000000000.parquet
python -m benchmarks.batch_api publications000000000000.parquet --export-input input.jsonl
python -m benchmarks.main_group_quality publications000000000000.parquet
python -m src.classification.batch input.jsonl output.jsonl --batch-size 64
```

The local Flask test client exercises JSON request and response handling, validation and inference. After warm-up, it replays the same 256 records three times per batch size, rotating the order. Index construction took 0.82 seconds and was excluded from those timings. Measured medians were 405 records/s at batch size 1, 501 at 16, and 497 at 64. File and API outputs had the same ordered predictions for every publication. The timings exclude network transport and concurrent clients. A separate real localhost request checked transport.

The quality check masks literal IPC codes and compares suggestions against the recorded primary IPC main group. Of the same 256 workload records, 254 had one unambiguous primary main group. The correct group ranked first for 13 (5.12%) and appeared in the top four for 30 (11.81%). This is a convenience sample of abstract-only inputs. A different relevant IPC group still counts as a miss against this single-label proxy. The 256 publications here are a different cohort from the archived 256 automotive routing cases.

[Recorded throughput, environment and hashes](benchmarks/results/batch_api.json) · [Recorded top-k retrieval results](benchmarks/results/main_group_quality.json)

## Next work in priority order

1. Inspect misses by IPC section and group frequency. The current method sums evidence across all matching definitions in each group. Compare that method with a per-group maximum or top-few average on development data. Reserve a new family-disjoint test cohort and freeze the chosen method before scoring it.
2. Add CI for the API contract, batch retry behavior and stored-metric checks. Keep full Parquet benchmarking a separate job so routine changes stay quick to verify.
3. Build a partitioned PySpark Parquet reader and writer that applies the same frozen index once per worker. Compare output parity, time, memory and throughput with the single-machine baseline on multiple pinned shards. Record actual executor count and hardware before making a distributed-processing claim.
