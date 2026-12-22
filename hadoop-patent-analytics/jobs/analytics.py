#!/usr/bin/env python3
"""Streaming workers for publication deduplication and annual IPC counts."""
from collections import Counter
from datetime import date
from itertools import groupby
import json
import re
import sys

PUBLICATION = re.compile(r"[A-Z]{2}-[A-Z0-9]+-[A-Z0-9]+")
IPC = re.compile(r"([A-H]\d{2}[A-Z])(\d{1,4})/\d{2,6}")


def validate(record):
    if not isinstance(record, list) or len(record) != 3:
        return "MalformedRows", None
    pid, published, codes = record
    if not isinstance(pid, str) or not PUBLICATION.fullmatch(pid):
        return "InvalidPublicationId", None
    if type(published) is not int:
        return "InvalidPublicationDate", None
    year, month_day = divmod(published, 10000)
    month, day = divmod(month_day, 100)
    try:
        date(year, month, day)
    except ValueError:
        return "InvalidPublicationDate", None
    if not isinstance(codes, list) or any(not isinstance(c, str) for c in codes):
        return "MalformedRows", None
    candidates = {"".join(code.split()) for code in codes if code.strip()}
    if len(candidates) != 1:
        return ("AmbiguousPrimaryIPC" if candidates else "MissingPrimaryIPC"), None
    match = IPC.fullmatch(candidates.pop())
    if match is None:
        return "InvalidPrimaryIPC", None
    return "ValidRows", (pid, str(year), f"{match[1]}{int(match[2])}/00")


def mapper(lines, counts):
    for line in lines:
        counts["InputRows"] += 1
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            counts["MalformedRows"] += 1
            continue
        outcome, fields = validate(record)
        counts[outcome] += 1
        if fields:
            print(*fields, sep="\t")


def deduplicate(lines, counts):
    for pid, records in groupby(lines, key=lambda row: row.split("\t", 1)[0]):
        first = next(records).rstrip("\n").split("\t", 1)[1]
        size, conflicts = 1, False
        for record in records:
            size += 1
            conflicts |= record.rstrip("\n").split("\t", 1)[1] != first
        if conflicts:
            counts["ConflictingPublications"] += 1
            counts["ConflictingRows"] += size
        else:
            counts["ExactDuplicateRows"] += size - 1
            counts["UniquePublications"] += 1
            print(pid, first, sep="\t")


def aggregate(lines, counts):
    for line in lines:
        _, year, ipc = line.rstrip("\n").split("\t")
        counts["PublicationsAggregated"] += 1
        print(f"{year}|section|{ipc[0]}\t1")
        print(f"{year}|group|{ipc}\t1")


def sum_counts(lines, _counts):
    for key, values in groupby(lines, key=lambda line: line.split("\t", 1)[0]):
        print(key, sum(int(line.split("\t", 1)[1]) for line in values), sep="\t")


def main():
    commands = {"validate": mapper, "deduplicate": deduplicate, "aggregate": aggregate, "sum": sum_counts}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit("usage: analytics.py validate|deduplicate|aggregate|sum")
    counts = Counter()
    commands[sys.argv[1]](sys.stdin, counts)
    for name, count in sorted(counts.items()):
        print(f"reporter:counter:PatentAnalytics,{name},{count}", file=sys.stderr)


if __name__ == "__main__":
    main()
