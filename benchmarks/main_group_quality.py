"""Audit top-k IPC retrieval on the throughput sample, using primary IPC as a proxy label."""
import argparse
import json
import re

from pathlib import Path
import pyarrow.parquet as pq

from benchmarks.batch_api import RESULTS, SHARD, digest, sample
from src.classification.local_index import LocalIndex, roll_up_to_main_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    args = parser.parse_args()
    if digest(args.shard) != json.loads(RESULTS.read_text())["shard_sha256"][SHARD]:
        parser.error("input does not match pinned public shard")
    rows = sample(args.shard, 256)
    ids = {row["id"] for row in rows}
    labels = {pid: set() for pid in ids}
    # Duplicate publication rows can carry additional classifications.
    for batch in pq.ParquetFile(args.shard).iter_batches(columns=["publication_number", "ipc"]):
        for row in batch.to_pylist():
            pid = row["publication_number"]
            if pid in ids:
                for item in row["ipc"] or []:
                    code = "".join((item["code"] or "").split())
                    if item["first"] and re.fullmatch(r"[A-H]\d{2}[A-Z]\d+/\d+", code):
                        labels[pid].add(roll_up_to_main_group(code))
    index = LocalIndex()
    eligible = [r for r in rows if len(labels[r["id"]]) == 1]
    hits = {1: 0, 4: 0}
    mask = re.compile(r"\b[A-HY]\d{2}[A-Z](?:\s*\d+\s*/\s*\d+)?\b", re.I)
    for start in range(0, len(eligible), 64):
        group = eligible[start:start+64]
        predicted = index.search([mask.sub(" ", r["text"]) for r in group])
        for record, codes in zip(group, predicted, strict=True):
            target, = labels[record["id"]]
            for k in hits:
                hits[k] += target in codes[:k]
    print(json.dumps({"sample": len(rows), "eligible": len(eligible),
                      "without_unique_primary_group": len(rows) - len(eligible),
                      "measure": "exact recorded primary IPC main group in top k; abstract only; IPC symbols masked",
                      "hits": hits, "fractions": {k: v / len(eligible) for k, v in hits.items()}}, indent=2))


if __name__ == "__main__":
    main()
