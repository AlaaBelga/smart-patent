"""Classify English summaries from JSON Lines with bounded batches and atomic output."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .local_index import LocalIndex

MAX_RECORDS = 64
MAX_TEXT = 8192
MAX_ID = 128
MAX_BODY = 2 * 1024 * 1024


class InputError(ValueError):
    pass


def classify(index, records):
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise InputError(f"records must be an array of 1 to {MAX_RECORDS} objects")
    for pos, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {"id", "text"}:
            raise InputError(f"records[{pos}] must contain exactly id and text")
        for field, limit in (("id", MAX_ID), ("text", MAX_TEXT)):
            value = record[field]
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise InputError(f"records[{pos}].{field} must be a nonblank string of at most {limit} characters")
    matches = index.search([r["text"] for r in records])
    return [{"id": r["id"], "codes": codes} for r, codes in zip(records, matches, strict=True)]


def process_file(index, source, destination, batch_size=MAX_RECORDS):
    if not 1 <= batch_size <= MAX_RECORDS:
        raise InputError(f"batch size must be 1 to {MAX_RECORDS}")
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise InputError("use a separate output file")
    temp = None
    try:
        with source.open("rb") as reader, NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as writer:
            temp = Path(writer.name)
            records = []
            line_number = 0

            def flush():
                try:
                    for row in classify(index, records):
                        writer.write(json.dumps(row) + "\n")
                except InputError as exc:
                    first = line_number - len(records) + 1
                    raise InputError(f"batch starting on line {first}: {exc}") from exc
                records.clear()

            while line := reader.readline(MAX_BODY + 1):
                line_number += 1
                if len(line) > MAX_BODY:
                    raise InputError(f"line {line_number} exceeds the byte limit")
                try:
                    records.append(json.loads(line.decode("utf-8")))
                except (UnicodeError, ValueError, RecursionError) as exc:
                    raise InputError(f"invalid UTF-8 JSON on line {line_number}") from exc
                if len(records) == batch_size:
                    flush()
            if records:
                flush()
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--batch-size", type=int, choices=range(1, MAX_RECORDS + 1), default=MAX_RECORDS)
    args = parser.parse_args()
    try:
        process_file(LocalIndex(), args.input, args.output, args.batch_size)
    except (InputError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
