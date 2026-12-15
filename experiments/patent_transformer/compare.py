"""Run from repository root with run.py dependencies and Python 3.11+."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC, SVC

import run

parser = argparse.ArgumentParser()
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model-dir", type=Path)
parser.add_argument("--threads", type=int, default=2)
args = parser.parse_args()
args.max_length, args.batch_size, args.quantize = 96, 24, True
args.output.mkdir(exist_ok=True, parents=True)
result = args.output / "comparison.json"
if result.exists():
    parser.error("Comparison already scored")
base = Path(__file__).resolve().parent
manifest = json.loads((base / "results/split_manifest.json").read_text())
old = set(sum(manifest.values(), []))
rows, hashes, filters = run.read_patents(args.cache, 21)
first_ids = set()
codes = {}
for shard in sorted(hashes)[:16]:
    for row in pq.read_table(args.cache / shard, columns=["publication_number", "ipc"]).to_pylist():
        key = row["publication_number"]
        first_ids.add(key)
        for item in row["ipc"]:
            if item["first"] and item["code"]:
                codes[key] = "".join(item["code"].split())
# Prefer previously seen records in any connected component crossing cohorts.
rows.sort(key=lambda r: (r["id"] not in first_ids, r["publication"], r["id"], r["text"], r["label"]))
unique = run.duplicate_components(rows)
lookup = {row["id"]: row for row in unique}
splits = {name: [lookup[key] for key in manifest[name] if key in lookup] for name in ("train", "dev")}
splits["test"] = [r for r in unique if r["id"] not in first_ids]
assert not old.intersection(r["id"] for r in splits["test"])
labels = np.array(run.SECTIONS)
y = {k: np.array([r["label"] for r in v]) for k, v in splits.items()}
assert all(set(values) == set(labels) for values in y.values())
print("Split sizes", {k: len(v) for k, v in splits.items()}, flush=True)
texts = {k: [r["text"] for r in v] for k, v in splits.items()}
with open("classes/ipc_definitions.csv", encoding="utf-8-sig") as file:
    definitions = {"".join(r["class_code"].split()): re.sub(r"\b[A-HY]\d{2}[A-Z]?\d*(?:/\d+)?\b", "", r["definition"])
                   for r in csv.DictReader(file)}
parents = [codes[r["id"]].split("/")[0] + "/00" for r in splits["train"]]
enriched = [t + " " + definitions.get(p, "") for t, p in zip(texts["train"], parents)]
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                             max_features=40000, sublinear_tf=True)),
])
x = normalize(features.fit_transform(texts["train"] + enriched))
n = len(parents)
membership = csr_matrix((y["train"][:, None] == labels).T.astype(float))
centers = normalize(membership @ x[:n] + 0.5 * (membership @ x[n:]))
svm = LinearSVC(C=2, class_weight="balanced", random_state=42).fit(x, np.tile(y["train"], 2))
vectors, runtime = run.embed(splits, args, args.output)
train = vectors("train")
models = {c: SVC(C=c, probability=True, class_weight="balanced", random_state=42).fit(train, y["train"])
          for c in (1, 5, 20)}


def scores(split, candidates):
    sparse = normalize(features.transform(texts[split]))
    hierarchy = svm.decision_function(sparse) + (sparse @ centers.T).toarray()
    dense = vectors(split)
    return hierarchy, {c: models[c].predict_proba(dense) for c in candidates}


def predict(hierarchy, probabilities, config):
    weight = config["encoder_weight"]
    lexical = softmax(hierarchy / config["temperature"], axis=1)
    combined = weight * probabilities[config["C"]] + (1 - weight) * lexical
    return labels[combined.argmax(1)]


h, p = scores("dev", models)
trials = []
for c in models:
    for temperature in (0.15, 0.3, 0.6, 1):
        for weight in (0, 0.25, 0.5, 0.75, 1):
            if (weight == 0 and c != 1) or (weight in (0, 1) and temperature != 1):
                continue
            config = dict(C=c, temperature=temperature, encoder_weight=weight)
            trials.append({**config, **run.metrics(y["dev"], predict(h, p, config))})


def rank(t):
    return min(t["accuracy"], t["macro_f1"]), t["macro_f1"], t["accuracy"]


selected = {}
for name, weights in {"hierarchy": [0], "PatentSBERTa_SVM": [1], "combined": [.25, .5, .75]}.items():
    selected[name] = max((t for t in trials if t["encoder_weight"] in weights), key=rank)
print("Selected on development", selected, flush=True)
winner = max(selected, key=lambda name: rank(selected[name]))
h, p = scores("test", {t["C"] for t in selected.values()})
test = {}
for name, config in selected.items():
    pred = predict(h, p, config)
    test[name] = {**run.metrics(y["test"], pred),
                  "confusion": confusion_matrix(y["test"], pred, labels=labels).tolist()}
run.write_json(result, dict(test=test, selection=selected, validation_winner=winner,
                            validation_trials=trials, labels=run.SECTIONS, hashes=hashes,
                            runtime=runtime, codespaces=run.os.getenv("CODESPACES") == "true",
                            parent_matches=sum(k in definitions for k in parents),
                            ids={k: [r["id"] for r in v] for k, v in splits.items()}))
print({k: (v["accuracy"], v["macro_f1"]) for k, v in test.items()})
