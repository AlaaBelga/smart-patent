"""Independently aggregate original JSONL and compare the HDFS job exports."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


def oracle(directory):
    candidates = defaultdict(set)
    audit = Counter()
    for file in sorted(directory.glob("*.jsonl")):
        for line in file.open(encoding="utf-8"):
            audit["input_rows"] += 1
            pid, published, codes = json.loads(line)
            if not re.fullmatch(r"[A-Z]{2}-[A-Z0-9]+-[A-Z0-9]+", pid or ""):
                audit["invalid_publication_id"] += 1
                continue
            try:
                if not isinstance(published, int) or len(str(published)) != 8:
                    raise ValueError
                year = datetime.strptime(str(published), "%Y%m%d").year
            except ValueError:
                audit["invalid_publication_date"] += 1
                continue
            symbols = {re.sub(r"\s+", "", c) for c in codes} - {""}
            if not symbols:
                audit["missing_primary_ipc"] += 1
                continue
            if len(symbols) > 1:
                audit["ambiguous_primary_ipc"] += 1
                continue
            match = re.fullmatch(r"([A-H][0-9]{2}[A-Z])([0-9]{1,4})/[0-9]{2,6}", symbols.pop())
            if not match:
                audit["invalid_primary_ipc"] += 1
                continue
            audit["valid_rows"] += 1
            candidates[pid].add((year, f"{match[1]}{int(match[2])}/00"))
    publications = {}
    counts = Counter()
    for pid, entries in candidates.items():
        if len(entries) != 1:
            audit["conflicting_publications"] += 1
            continue
        year, group = entries.pop()
        publications[pid] = f"{year}\t{group}"
        counts[f"{year}|group|{group}"] += 1
        counts[f"{year}|section|{group[0]}"] += 1
    return publications, counts, audit


def read_outputs(directory):
    result = {}
    for file in sorted(directory.glob("part-*")):
        for line in file.open(encoding="utf-8"):
            key, value = line.rstrip("\n").split("\t", 1)
            if key in result:
                raise ValueError(f"duplicate output key: {key}")
            result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args()
    pubs, expected, audit = oracle(args.inputs)
    if not pubs:
        raise ValueError("No eligible publications were available to verify")
    actual = read_outputs(args.outputs / "publications")
    counts = {k: int(v) for k, v in read_outputs(args.outputs / "ipc_counts").items()}
    if pubs != actual or counts != expected:
        raise ValueError("HDFS outputs differ from reference")
    years = {key.split("|")[0] for key in counts}
    groups = {key.split("|")[-1] for key in counts if "|group|" in key}
    print(json.dumps(dict(audit, verified_publications=len(actual), exact_parity=True,
                          output_keys=len(counts), distinct_main_groups=len(groups),
                          year_range=[min(years), max(years)],
                          section_year_keys=sum("|section|" in key for key in counts),
                          main_group_year_keys=sum("|group|" in key for key in counts),
                          output_sha256=sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest()),
                     indent=2))


if __name__ == "__main__":
    main()
