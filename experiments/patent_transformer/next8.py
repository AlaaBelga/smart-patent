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
result = args.output / "next8.json"
if result.exists():
    parser.error("Use an empty results directory")

rows = []
old_families = set()
sources = [args.cache / f"publications{i:012d}.parquet" for i in range(49)]
sources.extend(Path("extra") / f"{i}.parquet" for i in range(12))
for index, path in enumerate(sources):
    for batch in pq.ParquetFile(path).iter_batches(columns=run.COLUMNS, batch_size=2048):
        for rec in batch.to_pylist():
            family = rec["family_id"]
            priority = rec["priority_date"] or 0
            date = rec["publication_date"] or 0
            if not family or not rec["publication_number"] or not 0 < priority <= date:
                continue
            if priority <= run.CHECKPOINT_CUTOFF or index < 49:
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
rows.sort(key=lambda r: (not r["prior"], r["index"] >= 49, r["id"]))
unique = run.duplicate_components(rows)
prior = [r for r in unique if r["prior"]]
fresh = [r for r in unique if not r["prior"]]
print("Prior", len(prior), "fresh", Counter(r["label"] for r in fresh), flush=True)
# Keep all earlier experiments in the training pool. Split new publications once.
new_train, test = train_test_split(fresh, test_size=0.35, random_state=93, stratify=[r["label"] for r in fresh])
extra_train, dev = train_test_split(new_train, test_size=0.35, random_state=93, stratify=[r["label"] for r in new_train])
splits = dict(train=prior + extra_train, dev=dev, test=test)
y = {k: np.array([r["label"] for r in v]) for k,v in splits.items()}
assert all(set(a) == set(labels) for a in y.values())
support = {k: dict(Counter(v.tolist())) for k,v in y.items()}
print(support, flush=True)
vectors, runtime = run.embed(splits, args, args.output)
train_vectors = vectors("train")
dev_vectors = vectors("dev")
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from scipy.special import softmax
from sklearn.neighbors import KNeighborsClassifier

def text(split):
    return [r["text"] for r in splits[split]]


lexical = FeatureUnion([
    ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)),
    ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4,
                                   sublinear_tf=True, max_features=80000))])
words = normalize(lexical.fit_transform(text("train")))
dev_words = normalize(lexical.transform(text("dev")))
counts = support["train"]
weights = {k: (len(y["train"])/(8*v))**0.5 for k,v in counts.items()}
trials = []
candidates = {}
classes = np.unique(y["train"])


def score(split, probabilities):
    predicted = classes[probabilities.argmax(1)]
    return dict(accuracy=accuracy_score(y[split], predicted),
                macro_f1=f1_score(y[split], predicted, labels=labels, average="macro", zero_division=0))


def rank(trial):
    return min(trial["accuracy"], trial["macro_f1"]), trial["macro_f1"], trial["accuracy"]


def matrix(kind, dense, sparse):
    if kind == "encoder":
        return dense
    if kind == "lexical":
        return sparse
    return normalize(hstack([sparse, dense], format="csr"))


def probabilities(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return softmax(model.decision_function(features) * 3, axis=1)


def evaluate(kind, name, model):
    model.fit(matrix(kind, train_vectors, words), y["train"])
    pred = probabilities(model, matrix(kind, dev_vectors, dev_words))
    trial = dict(kind=kind, model=name, **score("dev", pred))
    trials.append(trial)
    if kind not in candidates or rank(trial) > rank(candidates[kind][0]):
        candidates[kind] = trial, model, pred
    print(trial, flush=True)


for kind in ("encoder", "lexical", "combined"):
    for c in (0.2, 2):
        for name, weight in (("none", None), ("sqrt", weights), ("balanced", "balanced")):
            evaluate(kind, f"linear-{c}-{name}", LinearSVC(C=c, class_weight=weight, dual=True,
                                                          random_state=42, max_iter=4000))
for c in (3, 12):
    evaluate("encoder", f"rbf-{c}", SVC(C=c, class_weight=weights))
for c in (3, 30):
    evaluate("encoder", f"logistic-{c}", LogisticRegression(C=c, class_weight=weights, max_iter=500))
for neighbors in (5, 25):
    evaluate("encoder", f"neighbors-{neighbors}", KNeighborsClassifier(n_neighbors=neighbors, weights="distance"))
mixtures = []
for i in range(11):
    for j in range(11-i):
        mix = dict(zip(candidates, [i/10, j/10, (10-i-j)/10]))
        dev_pred = sum(mix[k]*v[2] for k,v in candidates.items())
        mixtures.append(dict(weights=mix, **score("dev", dev_pred)))
selected = max(mixtures, key=rank)
print("Chosen", selected, flush=True)
# Only the validation-selected model or mixture reaches the test set.
test_vectors = vectors("test")
test_words = normalize(lexical.transform(text("test")))
test_pred = sum(selected["weights"][k]*probabilities(v[1], matrix(k, test_vectors, test_words))
                for k,v in candidates.items() if selected["weights"][k])
predicted = classes[test_pred.argmax(1)]
test_scores = score("test", test_pred)
print(test_scores, flush=True)
run.write_json(result, dict(test=test_scores, validation=selected, trials=trials, mixtures=mixtures,
                            components={k:v[0] for k,v in candidates.items()}, support=support,
                            source=run.DATASET, revision=run.DATA_REVISION, model=run.MODEL,
                            model_revision=run.MODEL_REVISION, runtime=runtime, groups=groups,
                            predictions=predicted.tolist(), labels=labels,
                            confusion=confusion_matrix(y["test"], predicted, labels=labels).tolist(),
                            report=classification_report(y["test"], predicted, labels=labels, output_dict=True, zero_division=0),
                            manifest={k: [[r["id"],r["family"],r["ipc"],r["label"]] for r in v] for k,v in splits.items()}))
