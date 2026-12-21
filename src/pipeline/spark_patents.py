"""Validate public patent Parquet and run offline IPC retrieval on Spark partitions."""
import argparse
from functools import lru_cache, partial
from itertools import islice

from pyspark import SparkFiles
from pyspark.sql import SparkSession, functions as F

from src.classification.batch import MAX_ID, MAX_RECORDS, MAX_TEXT, classify
from src.classification.local_index import DEFINITIONS, LocalIndex

OUTPUT_SCHEMA = "id string, codes array<string>"


def prepare_public(source):
    abstracts = source.select(
        F.regexp_replace("publication_number", r"(?U)^\s+|\s+$", "").alias("id"),
        F.explode("abstract_localized").alias("abstract"),
    )
    return (
        abstracts.where((F.col("abstract.language") == "en") & (F.col("abstract.truncated") == False))
        .select("id", F.regexp_replace("abstract.text", r"(?U)^\s+|\s+$", "").alias("text"))
        .where(F.length("id").between(1, MAX_ID) & F.length("text").between(1, MAX_TEXT))
        .groupBy("id").agg(F.min("text").alias("text"))
    )


@lru_cache(maxsize=1)
def worker_index(filename):
    return LocalIndex(SparkFiles.get(filename))


def classify_partition(rows, filename):
    batch = list(islice(rows, MAX_RECORDS))
    if batch:
        index = worker_index(filename)
        while batch:
            yield from (
                (result["id"], result["codes"])
                for result in classify(index, [{"id": row.id, "text": row.text} for row in batch])
            )
            batch = list(islice(rows, MAX_RECORDS))


def predict(spark, prepared, partitions):
    spark.sparkContext.addFile(str(DEFINITIONS))
    worker = partial(classify_partition, filename=DEFINITIONS.name)
    ranked = prepared.select("id", "text").repartition(partitions, "id").rdd.mapPartitions(worker)
    return spark.createDataFrame(ranked, OUTPUT_SCHEMA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Public Google Patents Parquet path")
    parser.add_argument("output", help="New output Parquet directory")
    parser.add_argument("--partitions", type=int, default=4)
    args = parser.parse_args()
    if args.partitions < 1:
        parser.error("partitions must be positive")
    spark = SparkSession.builder.appName("Smart Patent IPC").getOrCreate()
    try:
        prepared = prepare_public(spark.read.parquet(args.input))
        predict(spark, prepared, args.partitions).write.mode("errorifexists").parquet(args.output)
    finally:
        spark.stop()
