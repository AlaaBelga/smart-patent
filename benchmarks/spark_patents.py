"""Benchmark Spark and the existing JSON Lines job on identical public abstracts."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from subprocess import run
import sys
from time import perf_counter

import pyarrow.parquet as pq
from pyspark.sql import SparkSession

from benchmarks.batch_api import digest
from src.pipeline.spark_patents import predict, prepare_public


def timed(action):
    start = perf_counter()
    action()
    return perf_counter() - start


def canonical(records):
    records = [(r["id"], r["codes"]) for r in records]
    if len({pid for pid, _ in records}) != len(records):
        raise RuntimeError("duplicate IDs in output")
    return sorted(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if min(args.limit, args.workers, args.runs) < 1:
        parser.error("limit, workers and runs must be positive")
    args.output.mkdir()
    prepared_path = args.output / "prepared.parquet"
    legacy_input = args.output / "prepared.jsonl"
    spark = (SparkSession.builder.master(f"local[{args.workers}]").appName("Smart Patent benchmark")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", str(args.workers))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        prepared = prepare_public(spark.read.parquet(str(args.input)))
        preparation = timed(lambda: prepared.orderBy("id").limit(args.limit)
                            .write.mode("errorifexists").parquet(str(prepared_path)))
        workload = sorted(pq.read_table(prepared_path).to_pylist(), key=lambda r: r["id"])
        if not workload:
            raise RuntimeError("empty benchmark workload")
        legacy_input.write_text("".join(json.dumps(row) + "\n" for row in workload), encoding="utf-8")
        times = {"jsonl": [], "spark": []}
        reference = None
        for i in range(args.runs):
            for method in (("jsonl", "spark") if i % 2 == 0 else ("spark", "jsonl")):
                dest = args.output / f"{method}-{i}"
                if method == "jsonl":
                    elapsed = timed(lambda: run(
                        [sys.executable, "-m", "src.classification.batch", str(legacy_input), str(dest)],
                        check=True, env=os.environ,
                    ))
                    with dest.open(encoding="utf-8") as stream:
                        actual = canonical(json.loads(line) for line in stream)
                else:
                    elapsed = timed(lambda: predict(spark, spark.read.parquet(str(prepared_path)), args.workers)
                                    .write.mode("errorifexists").parquet(str(dest)))
                    actual = canonical(pq.read_table(dest).to_pylist())
                if [pid for pid, _ in actual] != [row["id"] for row in workload]:
                    raise RuntimeError(f"{method} output IDs differ from input IDs")
                if reference is None:
                    reference = actual
                if actual != reference:
                    raise RuntimeError(f"{method} output differs from reference")
                times[method].append(elapsed)
        print(json.dumps({
            "records": len(workload),
            "source_sha256": digest(args.input),
            "input_jsonl_sha256": digest(legacy_input),
            "ordered_codes_match_by_publication_id": True,
            "output_sha256": sha256(json.dumps(reference).encode()).hexdigest(),
            "preparation_seconds": preparation,
            "spark_local_slots": args.workers,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "java": spark.sparkContext._jvm.java.lang.System.getProperty("java.version"),
            "versions": {p: version(p) for p in ("pyspark", "pyarrow", "scikit-learn", "scipy", "numpy", "pandas")},
            "elapsed_seconds": times,
        }, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
