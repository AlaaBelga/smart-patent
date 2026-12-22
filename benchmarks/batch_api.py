"""Time the local Flask request path on a pinned public Parquet sample."""
import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
from src.classification.api import create_app
from src.classification.batch import MAX_TEXT
from src.classification.local_index import DEFINITIONS, LocalIndex

SHARD = "publications000000000000.parquet"
RESULTS = Path(__file__).resolve().parents[1] / "experiments/patent_transformer/results/local-final.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sample(path, count):
    rows = []
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=["publication_number", "abstract_localized"], batch_size=256):
        for item in batch.to_pylist():
            pid = item["publication_number"]
            if not pid or pid in seen:
                continue
            for abstract in item["abstract_localized"] or []:
                text = (abstract["text"] or "").strip()
                if abstract["language"] == "en" and not abstract["truncated"] and 0 < len(text) <= MAX_TEXT:
                    rows.append({"id": pid, "text": text})
                    seen.add(pid)
                    break
            if len(rows) == count:
                return rows
    raise ValueError("insufficient unique eligible publications")


def replay(client, rows, size):
    predicted = []
    for start in range(0, len(rows), size):
        response = client.post("/v1/classify", json={"records": rows[start:start + size]})
        if response.status_code != 200:
            raise RuntimeError(response.get_data(as_text=True))
        predicted.extend(response.get_json()["results"])
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--export-input", type=Path, help="write the public workload as JSON Lines")
    args = parser.parse_args()
    artifact = json.loads(RESULTS.read_text())
    shard_sha = digest(args.shard)
    if shard_sha != artifact["shard_sha256"][SHARD]:
        parser.error("input does not match pinned public shard")
    rows = sample(args.shard, 256)
    lines = "".join(json.dumps(r) + "\n" for r in rows).encode()
    if args.export_input:
        args.export_input.write_bytes(lines)
    start = perf_counter()
    index = LocalIndex()
    build = perf_counter() - start
    client = create_app(index).test_client()
    sizes = (1, 16, 64)
    for size in sizes:
        replay(client, rows[:size], size)
    times = {n: [] for n in sizes}
    reference = None
    for cycle in range(3):
        for size in sizes[cycle:] + sizes[:cycle]:
            start = perf_counter()
            results = replay(client, rows, size)
            times[size].append(perf_counter() - start)
            if [r["id"] for r in results] != [r["id"] for r in rows]:
                raise RuntimeError("ID or order mismatch")
            if reference is None:
                reference = results
            if reference != results:
                raise RuntimeError("predictions differ across replays")
    print(json.dumps({
        "method": "sequential Flask test client; warm index; three rotated rounds; no network",
        "dataset": artifact["dataset"], "revision": artifact["dataset_revision"], "shard": SHARD,
        "shard_sha256": shard_sha, "workload_sha256": sha256(lines).hexdigest(),
        "publications": len(rows), "definitions": len(index.frame), "definitions_sha256": digest(DEFINITIONS),
        "index_build_seconds": build, "identical_ordered_predictions": True,
        "predictions_sha256": sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest(),
        "with_matches": sum(bool(row["codes"]) for row in reference),
        "runs": {size: {"seconds": secs, "median_records_per_second": len(rows) / median(secs)}
                 for size, secs in times.items()},
        "platform": platform.platform(), "python": platform.python_version(),
        "versions": {p: version(p) for p in ("Flask", "Werkzeug", "scikit-learn", "numpy", "scipy", "pandas", "pyarrow")}
    }, indent=2))


if __name__ == "__main__":
    main()
