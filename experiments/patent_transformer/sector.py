"""Score the manually title-screened automotive holdout after running automotive.py."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

folder = Path(sys.argv[1])
data = np.load(folder / "audit.npz")
ids = Path(__file__).with_name("automotive_ids.txt").read_text().splitlines()
mask = np.isin(data["ids"], ids)
assert mask.sum() == len(ids) == len(set(ids))
actual = data["truth"][mask]
labels, counts = np.unique(actual, return_counts=True)
majority = labels[counts.argmax()]
report = {"selection": "Manual English title review of automotive keywords, including road vehicles, components, production and parking. Excludes obvious rail, drone and industrial vehicles. Exploratory subset of compare.py test cohort.",
          "support": dict(zip(labels.tolist(), counts.tolist())), "models": {}}
for model in ("hierarchy", "PatentSBERTa_SVM", "combined", "majority"):
    predicted = data[model][mask] if model != "majority" else np.full_like(actual, majority)
    result = {"accuracy": accuracy_score(actual, predicted),
              "correct": int(sum(actual == predicted)),
              "macro_f1": f1_score(actual, predicted, labels=labels, average="macro", zero_division=0),
              "per_class": classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)}
    report["models"][model] = result
report["cases"] = {str(data["ids"][i]): [str(data[k][i]) for k in ("truth", "hierarchy", "PatentSBERTa_SVM", "combined")]
                   for i in np.where(mask)[0]}
report["case_order"] = ["truth", "hierarchy", "PatentSBERTa_SVM", "combined"]
(folder / "automotive.json").write_text(json.dumps(report, indent=2) + "\n")
