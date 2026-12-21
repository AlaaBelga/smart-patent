"""Compare unmodified and parent-title TF-IDF on fixed development and fresh cohorts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.batch_api import digest
from benchmarks.ipc_ranking import DEV_SIZE, TEST_SIZE, cohort, histories, read_json, records, text_key
from src.classification.local_index import DEFINITIONS, MIN_SCORE, LocalIndex, group_scores

RESULTS = Path(__file__).resolve().parent / "results"
PARENT = re.compile(r"([A-H]\d{2}[A-Z])(\d{4})000000\t(.+)")
ROW_GROUP = 1


def load_titles():
    titles = {}
    hashes = {}
    for path in sorted(DEFINITIONS.parent.glob("EN_ipc_section_?_title_list_20260101.txt")):
        hashes[path.name] = digest(path)
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = PARENT.fullmatch(line)
            if match:
                titles.setdefault(f"{match[1]} {int(match[2])}/00", match[3].strip().lower())
    if len(hashes) != 8 or not titles:
        raise ValueError("missing IPC title lists")
    return titles, hashes


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def compare(rows, titles):
    ranks = {}
    for name, context in (("current", None), ("parent_titles", titles)):
        index = LocalIndex(parent_titles=context)
        predictions = []
        for offset in range(0, len(rows), 64):
            batch = rows[offset:offset + 64]
            for indices, weights in index.definition_scores([row["text"] for row in batch]):
                scores = group_scores(((index.groups[i], w) for i, w in zip(indices, weights)
                                       if w > MIN_SCORE), "sum")
                predictions.append([g for g, _ in scores.most_common(50)])
        ranks[name] = predictions
    scores, paired = {}, {}
    for k in (1, 4, 50):
        flags = {name: [row["group"] in pred[:k] for row, pred in zip(rows, preds, strict=True)]
                 for name, preds in ranks.items()}
        scores[f"top{k}"] = {name: {"hits": sum(values), "rate": sum(values) / len(rows)}
                             for name, values in flags.items()}
        paired[f"top{k}"] = dict(Counter("both" if a and b else "current_only" if a else
                                        "parent_only" if b else "neither"
                                        for a, b in zip(flags["current"], flags["parent_titles"], strict=True)))
    return {"scores": scores, "paired": paired, "cohort_sha256": fingerprint(rows),
            "publications": len(rows), "predictions_sha256": fingerprint(ranks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    parser.add_argument("dev_shard", type=Path)
    parser.add_argument("--previous-shard", type=Path)
    parser.add_argument("--fresh-shard", type=Path)
    args = parser.parse_args()
    original_dev = read_json(RESULTS / "ipc_ranking_dev.json")
    old = read_json(RESULTS / "ipc_ranking_test.json")
    if digest(args.dev_shard) != original_dev["development_shard_sha256"]:
        parser.error("wrong development shard")
    ids, families, texts = histories(args.dev_shard)
    dev = cohort(args.dev_shard, DEV_SIZE, ids, families, texts)
    if fingerprint(dev) != original_dev["cohort_sha256"]:
        parser.error("development cohort changed")
    titles, hashes = load_titles()
    metadata = {"title_count": len(titles), "title_list_sha256": hashes, "ipc_csv_sha256": digest(DEFINITIONS)}
    if args.phase == "dev":
        rows = dev
    else:
        frozen = read_json(RESULTS / "ipc_parent_titles_dev.json")
        if any(frozen[key] != value for key, value in metadata.items()):
            parser.error("index inputs changed since development")
        if args.previous_shard is None or args.fresh_shard is None:
            parser.error("test needs both --previous-shard and --fresh-shard")
        if digest(args.previous_shard) != old["projected_sha256"]:
            parser.error("wrong previous holdout shard")
        dev_rows = list(records(args.dev_shard))
        dev_families = {str(r["family_id"]) for r in dev_rows if r["family_id"]}
        old_rows = list(records(args.previous_shard))
        old_families = {str(r["family_id"]) for r in old_rows if r["family_id"]}
        old_cohort = cohort(args.previous_shard, TEST_SIZE, ids | {r["id"] for r in dev},
                            families | dev_families, texts | {text_key(r["text"]) for r in dev})
        if fingerprint(old_cohort) != old["cohort_sha256"]:
            parser.error("previous cohort changed")
        used_ids = {r["publication_number"] for r in dev_rows + old_rows}
        used_texts = texts | {text_key(r["text"]) for r in dev + old_cohort}
        rows = cohort(args.fresh_shard, TEST_SIZE, ids | used_ids,
                      families | dev_families | old_families, used_texts)
        overlap = {
            "development_families": len({r["family"] for r in rows} & dev_families),
            "previous_holdout_families": len({r["family"] for r in rows} & old_families),
            "prior_shard_publications": len({r["id"] for r in rows} & used_ids),
            "prior_cohort_abstracts": len({text_key(r["text"]) for r in rows} & used_texts),
        }
        if any(overlap.values()):
            raise ValueError(f"overlapping holdout: {overlap}")
        metadata.update(source_shard=old["source_shard"], revision=old["revision"], row_group=ROW_GROUP,
                        projected_sha256=digest(args.fresh_shard), overlap=overlap,
                        development_results_sha256=digest(RESULTS / "ipc_parent_titles_dev.json"))
    report = compare(rows, titles)
    if args.phase == "dev":
        for k in (1, 4):
            assert report["scores"][f"top{k}"]["current"] == original_dev["scores"]["sum"][f"top{k}"]
    print(json.dumps(dict(metadata, **report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
