"""Select an IPC aggregation on development patents and score it on a fresh shard."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from benchmarks.batch_api import RESULTS, SHARD, digest, sample
from src.classification.local_index import DEFINITIONS, LocalIndex, RANKINGS, roll_up_to_main_group

COLUMNS = ["publication_number", "family_id", "abstract_localized", "ipc"]
EXTRA_DATASET = "labofsahil/patents-publications-dataset"
EXTRA_REVISION = "4b67cee3bc34ec78f7d2173c227b6c827d038f20"
TEST_SHARD = "patents-publications-000000000001.parquet"
TEST_ROW_GROUP = 0
DEV_SIZE = 2000
TEST_SIZE = 3000
SEED = "smart-patent-ipc-ranking-v1"
GROUP_CODE = re.compile(r"[A-H]\d{2}[A-Z]\d+/\d+")
INLINE_CODE = re.compile(r"\b[A-HY]\d{2}[A-Z]\s*\d+\s*/\s*\d+\b", re.I)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_key(text):
    return sha256(" ".join(TOKEN.findall(text.casefold())).encode()).hexdigest()


def histories(dev_path):
    """Exclude earlier evaluation publications and available family IDs."""
    root = RESULTS.parent
    ids = set()
    families = set()
    for name in ("split_manifest", "comparison", "automotive8", "next8"):
        data = read_json(root / f"{name}.json")
        manifest = data.get("manifest", data.get("ids", data))
        for rows in manifest.values():
            for row in rows:
                ids.add(row if isinstance(row, str) else row[0])
                if name == "next8":
                    families.add(str(row[1]))
    earlier = sample(dev_path, 256)
    ids.update(row["id"] for row in earlier)
    texts = {text_key(INLINE_CODE.sub(" ", row["text"])) for row in earlier}
    return ids, families, texts


def records(path):
    for batch in pq.ParquetFile(path).iter_batches(columns=COLUMNS, batch_size=512):
        yield from batch.to_pylist()


def cohort(path, size, excluded_ids, excluded_families, excluded_texts):
    by_id = {}
    for row in records(path):
        pid, family = row["publication_number"], row["family_id"]
        if not pid or not family or pid in excluded_ids or str(family) in excluded_families:
            continue
        entry = by_id.setdefault(pid, {"id": pid, "families": set(), "groups": set(), "texts": set()})
        entry["families"].add(str(family))
        codes = ["".join((i["code"] or "").split()) for i in (row["ipc"] or []) if i["first"]]
        entry["groups"].update(roll_up_to_main_group(code) if GROUP_CODE.fullmatch(code) else ""
                               for code in codes)
        for abstract in row["abstract_localized"] or []:
            if abstract["language"] != "en" or abstract["truncated"]:
                continue
            text = " ".join(INLINE_CODE.sub(" ", abstract["text"] or "").split())
            if 0 < len(text) <= 8192 and len(TOKEN.findall(text)) >= 20:
                entry["texts"].add(text)

    # Sampling depends only on publication ID. Eligibility requires a unique
    # primary group. Keep one publication per family and normalized exact text.
    hashes = {pid: sha256(f"{SEED}:{pid}".encode()).digest() for pid in by_id}
    chosen = []
    seen_families, seen_texts = set(excluded_families), set(excluded_texts)
    for pid in sorted(by_id, key=hashes.__getitem__):
        row = by_id[pid]
        if len(row["groups"]) != 1 or "" in row["groups"] or len(row["families"]) != 1:
            continue
        if len(row["texts"]) != 1:
            continue
        family, = row["families"]
        text, = row["texts"]
        key = text_key(text)
        if family in seen_families or key in seen_texts:
            continue
        seen_families.add(family)
        seen_texts.add(key)
        chosen.append(dict(id=pid, family=family, text=text, group=next(iter(row["groups"]))))
        if len(chosen) == size:
            return chosen
    raise ValueError(f"expected {size} eligible patents, found {len(chosen)}")


def holdout_cohort(dev_shard, test_shard, dev, ids, families, texts):
    dev_families = {str(r["family_id"]) for r in records(dev_shard) if r["family_id"]}
    test = cohort(test_shard, TEST_SIZE, ids | {r["id"] for r in dev}, families | dev_families,
                  texts | {text_key(r["text"]) for r in dev})
    overlap = {
        "family_ids_with_any_development_shard_row": len({r["family"] for r in test} & dev_families),
        "selected_publication_ids": len({r["id"] for r in test} & {r["id"] for r in dev}),
        "selected_exact_normalized_abstracts": len({text_key(r["text"]) for r in test} &
                                                   {text_key(r["text"]) for r in dev}),
    }
    if any(overlap.values()):
        raise ValueError(f"development/test overlap: {overlap}")
    return test, overlap


def evaluate(rows, methods):
    index = LocalIndex()
    hits = {m: {"top1": 0, "top4": 0} for m in methods}
    trace = sha256()
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        texts = [r["text"] for r in chunk]
        ranks = (index.compare_rankings(texts) if len(methods) > 1 else
                 [{methods[0]: codes} for codes in index.search(texts, ranking=methods[0])])
        for row, predictions in zip(chunk, ranks, strict=True):
            for method, codes in predictions.items():
                hits[method]["top1"] += row["group"] in codes[:1]
                hits[method]["top4"] += row["group"] in codes
            trace.update(json.dumps([row["id"], row["family"], row["group"], predictions],
                                    sort_keys=True).encode() + b"\n")
    return {
        "publications": len(rows),
        "section_support": dict(sorted(Counter(r["group"][0] for r in rows).items())),
        "cohort_sha256": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "prediction_trace_sha256": trace.hexdigest(),
        "scores": {m: {k: {"hits": n, "rate": n / len(rows)} for k, n in counts.items()}
                   for m, counts in hits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    parser.add_argument("dev_shard", type=Path)
    parser.add_argument("--selection", type=Path, required=True,
                        help="new output file in dev phase, frozen results input in test phase")
    parser.add_argument("--test-shard", type=Path,
                        help="projected Parquet from the pinned test row group")
    args = parser.parse_args()
    archived = read_json(RESULTS)
    dev_hash = digest(args.dev_shard)
    if dev_hash != archived["shard_sha256"][SHARD]:
        parser.error("development input does not match the pinned shard")
    ids, families, texts = histories(args.dev_shard)
    dev = cohort(args.dev_shard, DEV_SIZE, ids, families, texts)
    provenance = {
        "development_shard_sha256": dev_hash,
        "ipc_csv_sha256": digest(DEFINITIONS),
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "pyarrow")},
    }
    if args.phase == "dev":
        outcome = evaluate(dev, RANKINGS)
        scores = outcome["scores"]
        winner = max(RANKINGS, key=lambda m: (scores[m]["top4"]["hits"], scores[m]["top1"]["hits"]))
        selection = dict(provenance, **outcome, winner=winner,
                         rule="maximize development top-4, then top-1, then sum/max/top3 order")
        with args.selection.open("x", encoding="utf-8") as stream:
            json.dump(selection, stream, indent=2)
            stream.write("\n")
        print(json.dumps(selection, indent=2))
        return

    if args.test_shard is None:
        parser.error("test phase requires --test-shard")
    selected = read_json(args.selection)
    if any(selected[key] != value for key, value in provenance.items()):
        parser.error("selection was recorded with different data or dependencies")
    if selected["cohort_sha256"] != sha256(json.dumps(dev, sort_keys=True).encode()).hexdigest():
        parser.error("development cohort differs from the frozen selection")
    test, overlap = holdout_cohort(args.dev_shard, args.test_shard, dev, ids, families, texts)
    outcome = evaluate(test, (selected["winner"],))
    print(json.dumps(dict(provenance, **outcome, selection_sha256=digest(args.selection),
                          dataset=EXTRA_DATASET, revision=EXTRA_REVISION, source_shard=TEST_SHARD,
                          row_group=TEST_ROW_GROUP, projected_sha256=digest(args.test_shard),
                          overlap=overlap), indent=2))


if __name__ == "__main__":
    main()
