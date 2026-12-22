"""Compare frozen ranking rules and trace exact primary IPC misses on the same holdout."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmarks.batch_api import digest
from benchmarks.ipc_ranking import (
    DEV_SIZE, GROUP_CODE, cohort, histories, holdout_cohort, read_json, records,
)
from src.classification.local_index import DEFINITIONS, MIN_SCORE, LocalIndex, group_scores, roll_up_to_main_group

RESULTS_DIR = Path(__file__).resolve().parent / "results"
METHODS = ("sum", "top3")


def other_assigned_groups(path, rows):
    groups = {row["id"]: set() for row in rows}
    for record in records(path):
        pid = record["publication_number"]
        if pid in groups:
            codes = ("".join((item["code"] or "").split()) for item in (record["ipc"] or []))
            groups[pid].update(roll_up_to_main_group(code) for code in codes if GROUP_CODE.fullmatch(code))
    for row in rows:
        groups[row["id"]].discard(row["group"])
    return groups


def rank_and_reason(group, scores, indexed, positive):
    if group not in indexed:
        return None, "group_absent_from_index"
    if group not in positive:
        return None, "no_positive_definition_similarity"
    if group not in scores:
        return None, "every_match_at_or_below_threshold"
    rank = next(i for i, (g, _) in enumerate(scores.most_common(), 1) if g == group)
    return rank, "hit" if rank <= 4 else "qualified_but_outside_top4"


def relative_match(group, suggestions, alternatives):
    return {
        "another_assigned_group": bool(set(suggestions) & alternatives),
        "same_ipc_subclass": any(code[:4] == group[:4] for code in suggestions),
        "same_ipc_section": any(code[0] == group[0] for code in suggestions),
    }


def summary(values):
    return {"n": len(values), "median": median(values) if values else None}


def analyze(rows, alternatives):
    index = LocalIndex()
    indexed = Counter(index.groups)
    metrics = {m: Counter() for m in METHODS}
    reasons = {m: Counter() for m in METHODS}
    paired = {k: Counter() for k in ("top1", "top4")}
    near = {m: Counter() for m in METHODS}
    sections = {m: {s: Counter() for s in "ABCDEFGH"} for m in METHODS}
    common_misses = Counter()
    missing_targets = Counter()
    examples = {}
    competition = {m: {"winning_qualifying_definitions": [], "target_qualifying_definitions": [],
                       "target_to_winner_score_ratio": [], "winner_has_more_qualifying_definitions": 0,
                       "winner_has_stronger_peak": 0} for m in METHODS}
    trace = {m: sha256() for m in METHODS}
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        texts = [r["text"] for r in chunk]
        for row, (indices, weights) in zip(chunk, index.definition_scores(texts), strict=True):
            target = row["group"]
            by_group = {}
            for i, w in zip(indices, weights):
                by_group.setdefault(index.groups[i], []).append((i, w))
            matches = [(index.groups[i], w) for i, w in zip(indices, weights) if w > MIN_SCORE]
            qualifying = Counter(g for g, _ in matches)
            scores = {m: group_scores(matches, m) for m in METHODS}
            top = {m: [g for g, _ in scores[m].most_common(4)] for m in METHODS}
            outcomes = {m: rank_and_reason(target, scores[m], indexed, by_group) for m in METHODS}

            for measure, limit in (("top1", 1), ("top4", 4)):
                baseline, alternative = (target in top[m][:limit] for m in METHODS)
                label = ("both" if baseline and alternative else "sum_only" if baseline else
                         "top3_only" if alternative else "neither")
                paired[measure][label] += 1
            for m in METHODS:
                rank, reason = outcomes[m]
                reasons[m][reason] += 1
                metrics[m]["top1"] += int(rank == 1)
                metrics[m]["top4"] += int(reason == "hit")
                section = sections[m][target[0]]
                section["n"] += 1
                section["top1"] += int(rank == 1)
                section["top4"] += int(reason == "hit")
                trace[m].update(json.dumps([row["id"], row["family"], target, {m: top[m]}],
                                           sort_keys=True).encode() + b"\n")
                if reason != "hit":
                    near[m].update(relative_match(target, top[m], alternatives[row["id"]]))
                    if rank is not None:
                        near[m]["ranks_5_to_10"] += int(rank <= 10)
                if reason == "qualified_but_outside_top4":
                    leader = top[m][0]
                    info = competition[m]
                    info["winning_qualifying_definitions"].append(qualifying[leader])
                    info["target_qualifying_definitions"].append(qualifying[target])
                    info["target_to_winner_score_ratio"].append(float(scores[m][target] / scores[m][leader]))
                    info["winner_has_more_qualifying_definitions"] += int(qualifying[leader] > qualifying[target])
                    info["winner_has_stronger_peak"] += int(max(w for _, w in by_group[leader]) >
                                                           max(w for _, w in by_group[target]))

            if target in top["sum"] or target in top["top3"]:
                continue
            reason = outcomes["sum"][1]
            assert outcomes["top3"][1] == reason
            common_misses[reason] += 1
            if reason == "group_absent_from_index":
                missing_targets[target] += 1
            # Keep reproducible examples in deterministic cohort order.
            saved = examples.setdefault(reason, [])
            if len(saved) < 3:
                best_definitions = {}
                for group in dict.fromkeys([target] + top["sum"][:1] + top["top3"][:1]):
                    best = max(by_group.get(group, []), key=lambda item: item[1], default=None)
                    best_definitions[group] = None if best is None else {
                        "definition": str(index.frame.iloc[best[0]]["definition"])[:300],
                        "weighted_similarity": float(best[1]),
                        "qualifying_definitions": qualifying[group],
                    }
                saved.append({
                    "publication": row["id"], "target": target, "abstract_excerpt": row["text"][:420],
                    "suggestions": top, "target_rank": {m: outcomes[m][0] for m in METHODS},
                    "best_definitions": best_definitions,
                    "other_assigned_groups": sorted(alternatives[row["id"]]),
                })
    return {
        "publications": len(rows),
        "scores": {m: {k: {"hits": n, "rate": n / len(rows)} for k, n in counts.items()}
                   for m, counts in metrics.items()},
        "paired_outcomes": paired,
        "top4_miss_breakdown": {m: {k: n for k, n in counts.items() if k != "hit"}
                                for m, counts in reasons.items()},
        "shared_top4_miss_breakdown": common_misses,
        "missing_target_groups": dict(missing_targets.most_common()),
        "among_top4_misses": near,
        "among_qualified_top4_misses": {
            m: {k: summary(v) if isinstance(v, list) else v for k, v in counts.items()}
            for m, counts in competition.items()
        },
        "section_results": sections,
        "prediction_trace_sha256": {m: t.hexdigest() for m, t in trace.items()},
        "shared_miss_examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_shard", type=Path)
    parser.add_argument("test_shard", type=Path)
    args = parser.parse_args()
    frozen = read_json(RESULTS_DIR / "ipc_ranking_test.json")
    for name, path in (("development_shard_sha256", args.dev_shard),
                       ("projected_sha256", args.test_shard), ("ipc_csv_sha256", DEFINITIONS)):
        if digest(path) != frozen[name]:
            parser.error(f"{path} differs from the frozen experiment input")
    ids, families, texts = histories(args.dev_shard)
    dev = cohort(args.dev_shard, DEV_SIZE, ids, families, texts)
    rows, overlap = holdout_cohort(args.dev_shard, args.test_shard, dev, ids, families, texts)
    fingerprint = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if fingerprint != frozen["cohort_sha256"]:
        parser.error("reconstructed holdout does not match the original 3,000 patents and labels")
    report = analyze(rows, other_assigned_groups(args.test_shard, rows))
    if report["prediction_trace_sha256"]["top3"] != frozen["prediction_trace_sha256"]:
        parser.error("top-three predictions differ from the frozen run")
    print(json.dumps(dict(report, cohort_sha256=fingerprint, overlap=overlap), indent=2))


if __name__ == "__main__":
    main()
