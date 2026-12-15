"""Run from experiments/patent_transformer with the dependencies in requirements.txt."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
import run

# Map the first IPC symbol only. Unmapped technologies are outside this benchmark.
groups = {
    "Driver assistance": r"B60W(?:30|40|50|60)|B60K31|B62D15",
    "EV and batteries": r"B60L(?:1|3|7|8|15|50|53|55|58)|B60K(?:1|6|7|16)|B60W20",
    "Powertrain": r"B60K(?:3|5|8|13|15|17|20|23|25|26|28)|B60W10",
    "Brakes and suspension": r"B60[GT][0-9]+",
    "Vehicle electronics": r"B60Q[0-9]+|B60R(?:1|11|16)|B60K35",
    "Body and manufacturing": r"B60J[0-9]+|B62D(?:21|23|25|27|29|31|33|35|37|65)",
    "Thermal management": r"B60H[0-9]+|B60K11",
    "Occupant safety": r"B60R(?:21|22)",
}
labels = list(groups)
parser = argparse.ArgumentParser()
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model-dir", type=Path)
parser.add_argument("--threads", type=int, default=2)
args = parser.parse_args()
args.max_length, args.batch_size, args.quantize = 128, 24, True
args.cache.mkdir(exist_ok=True, parents=True)
args.output.mkdir(exist_ok=True, parents=True)
result = args.output / "automotive8.json"
if result.exists():
    parser.error("Use an empty results directory")

rows = []
old_families = set()
for index in range(49):
    name = f"publications{index:012d}.parquet"
    path = args.cache / name
    if not path.exists():
        partial = path.with_suffix(".tmp")
        urlretrieve(f"https://huggingface.co/datasets/{run.DATASET}/resolve/{run.DATA_REVISION}/{name}", partial)
        partial.replace(path)
    for batch in pq.ParquetFile(path).iter_batches(columns=run.COLUMNS, batch_size=2048):
        for rec in batch.to_pylist():
            family = rec["family_id"]
            priority = rec["priority_date"] or 0
            date = rec["publication_date"] or 0
            if not family or not rec["publication_number"] or not 0 < priority <= date:
                continue
            if priority <= run.CHECKPOINT_CUTOFF or index < 21:
                old_families.add(family)
            codes = {c["code"] for c in rec["ipc"] if c["first"] and c["code"]}
            if len(codes) != 1:
                continue
            code = "".join(codes.pop().split())
            topic = next((k for k, pat in groups.items() if re.fullmatch(pat, code.split("/")[0])), None)
            if not topic or not run.IPC.fullmatch(code):
                continue
            title = run.INLINE_CODE.sub(" ", run.english(rec["title_localized"])).strip()
            abstract = run.INLINE_CODE.sub(" ", run.english(rec["abstract_localized"])).strip()
            if not title or len(run.normalized_words(abstract)) < 20:
                continue
            rows.append(dict(id=rec["publication_number"], family=family, abstract=abstract,
                             text=title + ". " + abstract, label=topic, ipc=code, index=index))
for row in rows:
    row["prior"] = row["family"] in old_families
rows.sort(key=lambda r: (not r["prior"], r["id"]))
unique = run.duplicate_components(rows)
prior = [r for r in unique if r["prior"]]
fresh = [r for r in unique if not r["prior"]]
print("Prior", Counter(r["label"] for r in prior), "fresh", Counter(r["label"] for r in fresh), flush=True)
remaining, test = train_test_split(fresh, test_size=0.4, random_state=42, stratify=[r["label"] for r in fresh])
train, dev = train_test_split(remaining, test_size=1/3, random_state=42, stratify=[r["label"] for r in remaining])
splits = dict(train=prior + train, dev=dev, test=test)
y = {k: np.array([r["label"] for r in v]) for k,v in splits.items()}
assert all(set(a) == set(labels) for a in y.values())
support = {k: dict(Counter(v.tolist())) for k,v in y.items()}
print(support, flush=True)
vectors, runtime = run.embed(splits, args, args.output)
tfidf = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2)
tfidf.fit([r["text"] for r in splits["train"]])


def features(split):
    words = tfidf.transform([r["text"] for r in splits[split]])
    dense = vectors(split)
    return {"text": words, "encoder": dense, "combined": normalize(hstack([words, dense], format="csr"))}


def scores(split, pred):
    return dict(accuracy=accuracy_score(y[split], pred),
                macro_f1=f1_score(y[split], pred, labels=labels, average="macro", zero_division=0))


def rank(trial):
    return min(trial["accuracy"], trial["macro_f1"]), trial["macro_f1"], trial["accuracy"]


x_train, x_dev = features("train"), features("dev")
counts = support["train"]
rng = np.random.default_rng(42)
indices = np.arange(len(y["train"]))
extra = [rng.choice(indices[y["train"] == k], max(counts.values()) - counts[k]) for k in labels]
oversampled = np.concatenate([indices, *extra])
sqrt_weights = {k: (len(indices)/(len(labels)*v))**0.5 for k,v in counts.items()}
strategies = {"unweighted": None, "sqrt": sqrt_weights, "balanced": "balanced", "oversample": None}
trials, finalists = [], {}
for strategy, weights in strategies.items():
    sample = oversampled if strategy == "oversample" else indices
    for kind, matrix in x_train.items():
        for c in (0.1, 1, 5):
            model = LinearSVC(C=c, class_weight=weights, random_state=42, max_iter=5000)
            model.fit(matrix[sample], y["train"][sample])
            trial = dict(strategy=strategy, features=kind, C=c, **scores("dev", model.predict(x_dev[kind])))
            trials.append(trial)
            if strategy not in finalists or rank(trial) > rank(finalists[strategy][0]):
                finalists[strategy] = trial, model
winner = max(finalists, key=lambda k: rank(finalists[k][0]))
print("Validation winner", finalists[winner][0], flush=True)
x_test = features("test")
results = {}
for strategy, (trial, model) in finalists.items():
    pred = model.predict(x_test[trial["features"]])
    results[strategy] = dict(validation=trial, **scores("test", pred), predictions=pred.tolist(),
                             confusion=confusion_matrix(y["test"], pred, labels=labels).tolist(),
                             report=classification_report(y["test"], pred, labels=labels, output_dict=True, zero_division=0))
    print(strategy, trial, scores("test", pred), flush=True)
run.write_json(result, dict(dataset=run.DATASET, revision=run.DATA_REVISION, encoder=run.MODEL,
                            checkpoint=run.MODEL_REVISION, runtime=runtime, groups=groups, labels=labels,
                            support=support, removed=len(rows)-len(unique), selection=winner, trials=trials,
                            test=results, manifest={k: [[r["id"], r["ipc"], r["label"]] for r in v]
                                                    for k,v in splits.items()}))
