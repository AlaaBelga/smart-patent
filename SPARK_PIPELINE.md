# Smart Patent PySpark pipeline

This independent post-internship extension reads public Google Patents Parquet. Spark extracts English, untruncated abstracts and filters missing, blank or over-limit IDs and text. For repeated publication IDs, it keeps the lexicographically smallest eligible abstract so the output is independent of input order. It repartitions by publication ID and runs the shared IPC ranker in batches of up to 64. Each active Python worker loads the same bundled IPC definitions and can reuse its index across tasks. Output is Parquet with a publication ID and an ordered array of suggested IPC codes. Output row order is unspecified.

## Run locally

These commands use Python 3.12, PySpark 4.2.0, PyArrow 24.0.0, a working Java installation and the packages in `requirements-api.txt`. Run them from the repository root with fresh output paths.

```sh
python -m pip install -r requirements-api.txt pyspark==4.2.0 pyarrow==24.0.0
curl -fLsS -o patents.parquet \
  https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/resolve/deff048976080397c8770a1ce3324425540f3bdd/publications000000000000.parquet
export SPARK_LOCAL_IP=127.0.0.1 SPARK_LOCAL_HOSTNAME=localhost
export PYSPARK_PYTHON=python3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYSPARK_SUBMIT_ARGS='--master local[4] pyspark-shell' \
  python -m src.pipeline patents.parquet predictions --partitions 4
python -m benchmarks.spark_patents patents.parquet spark-benchmark --limit 10000 --workers 4 --runs 3
```

## Benchmark method

The benchmark validates and deduplicates the same public shard once, sorts the eligible IDs and selects up to 10,000. The recorded run had 9,131 eligible unique IDs out of 12,692 source rows, so it used every eligible ID. It serializes the resulting records to Parquet for Spark and UTF-8 JSON Lines for the existing batch command. Each timed run reads its prepared input, runs the original classifier, and writes results in its native format. The harness runs the real JSON Lines command in a new Python process each time. Spark runs in a shared local session with four task slots and may reuse initialized Python workers. Spark session startup, one-time data preparation, conversion to JSON Lines and output comparison are outside the timed runs. Preparation time is recorded separately. The experiment compares two runnable local paths with different storage formats and startup behavior. It does not measure multi-machine scaling.

After each run the benchmark verifies a single output row for every prepared publication ID and compares the complete ordered code arrays by ID. The benchmark records hashes, dependency versions and every elapsed time.

## Recorded results

The run used one Apple M2 Mac with 8 CPU cores and 16 GB of memory. Spark used four local task slots. Input preparation took 1.73 seconds.

| Job | Elapsed seconds across three runs | Median time | Median records/s |
|---|---|---:|---:|
| Existing JSON Lines command | 22.52, 23.52, 22.84 | 22.84 s | 400 |
| PySpark Parquet job | 10.01, 6.97, 6.74 | 6.97 s | 1,310 |

Both jobs returned exactly the same ordered IPC suggestions for all 9,131 publications in every run. The Spark median was 3.28× faster for the measured phase. The first Spark run, including worker and index initialization after the session had started, took 10.01 seconds.

[Raw benchmark timings, environment and checksums](benchmarks/results/spark_patents.json)
