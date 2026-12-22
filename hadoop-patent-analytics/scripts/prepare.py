"""Project pinned public Google Patents Parquet to balanced JSONL input files."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path

import pyarrow.parquet as pq


def prepare(sources, out, parts):
    out.mkdir()
    data = out / "input"
    data.mkdir()
    provenance = []
    count = 0
    with ExitStack() as stack:
        targets = [stack.enter_context((data / f"part-{i:02}.jsonl").open("w", encoding="utf-8"))
                   for i in range(parts)]
        for path in sources:
            source_rows = 0
            with path.open("rb") as stream:
                checksum = file_digest(stream, "sha256").hexdigest()
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(columns=["publication_number", "publication_date", "ipc"],
                                                  batch_size=4096):
                    for row in batch.to_pylist():
                        codes = [entry["code"] for entry in row["ipc"] or []
                                 if entry and entry["first"] and entry["code"]]
                        record = [row["publication_number"], row["publication_date"], codes]
                        targets[count % parts].write(json.dumps(record, separators=(",", ":")) + "\n")
                        count += 1
                        source_rows += 1
            provenance.append({"name": path.name, "rows": source_rows, "sha256": checksum})
    result = dict(input_rows=count, input_parts=parts, sources=provenance,
                  jsonl_bytes=sum(p.stat().st_size for p in data.iterdir()))
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--parts", type=int, default=8)
    args = parser.parse_args()
    if args.parts < 1:
        parser.error("parts must be positive")
    prepare(args.sources, args.out, args.parts)


if __name__ == "__main__":
    main()
