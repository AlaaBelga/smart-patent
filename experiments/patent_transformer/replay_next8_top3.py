"""Compute the archived automotive mixture's top three on the frozen split."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC, SVC

import run

EXPERIMENT = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.max_length, args.batch_size, args.quantize = 128, 24, True
    archived = json.loads((EXPERIMENT / "results/next8.json").read_text())
    manifest = archived["manifest"]
    wanted = {(pid, str(family), ipc) for rows in manifest.values() for pid, family, ipc, _ in rows}
    texts = {}
    inputs = [args.cache / f"publications{i:012d}.parquet" for i in range(49)]
    inputs += [args.extra / f"{i}.parquet" for i in range(12)]
    for path in inputs:
        for batch in pq.ParquetFile(path).iter_batches(columns=run.COLUMNS, batch_size=4096):
            for row in batch.to_pylist():
                pid, family = row["publication_number"], row["family_id"]
                if not pid or not family or not 0 < (row["priority_date"] or 0) <= (row["publication_date"] or 0):
                    continue
                codes = {c["code"] for c in row["ipc"] if c["first"] and c["code"]}
                if len(codes) != 1:
                    continue
                key = pid, str(family), "".join(codes.pop().split())
                if key in wanted and key not in texts:
                    title = run.INLINE_CODE.sub(" ", run.english(row["title_localized"])).strip()
                    abstract = run.INLINE_CODE.sub(" ", run.english(row["abstract_localized"])).strip()
                    if title and len(run.normalized_words(abstract)) >= 20:
                        texts[key] = title + ". " + abstract
        print("recovered", len(texts), "of", len(wanted), path.name, flush=True)
    if texts.keys() != wanted:
        raise ValueError(f"Missing {len(wanted - texts.keys())} frozen manifest records")
    splits = {s: [{"text": texts[(pid, str(family), ipc)], "label": label}
                  for pid, family, ipc, label in records] for s, records in manifest.items()}
    y = {s: np.array([row["label"] for row in rows]) for s, rows in splits.items()}
    classes = np.unique(y["train"])
    torch.backends.quantized.engine = "qnnpack"
    out = args.output
    out.mkdir(exist_ok=True)
    vectors, runtime = run.embed(splits, args, out)
    train = vectors("train")
    test = vectors("test")
    lexical = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)),
        ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4,
                                      sublinear_tf=True, max_features=80000)),
    ])
    words = normalize(lexical.fit_transform([r["text"] for r in splits["train"]]))
    test_words = normalize(lexical.transform([r["text"] for r in splits["test"]]))
    weights = {k: (len(y["train"])/(8*v))**0.5 for k,v in archived["support"]["train"].items()}
    expected = {"encoder": "rbf-3", "combined": "linear-2-balanced"}
    if (any(archived["components"][k]["model"] != v for k, v in expected.items())
            or archived["validation"]["weights"] != {"encoder": 0.3, "lexical": 0.0, "combined": 0.7}):
        raise ValueError("Archived model selection changed")
    encoder_head = SVC(C=3, class_weight=weights).fit(train, y["train"])
    hybrid_head = LinearSVC(C=2, class_weight="balanced", dual=True, random_state=42, max_iter=4000).fit(
        normalize(hstack([words, train], format="csr")), y["train"]
    )
    test_features = normalize(hstack([test_words, test], format="csr"))
    encoder_scores = softmax(encoder_head.decision_function(test) * 3, axis=1)
    hybrid_scores = softmax(hybrid_head.decision_function(test_features) * 3, axis=1)
    scores = 0.3 * encoder_scores + 0.7 * hybrid_scores
    ranked = classes[np.argsort(-scores, axis=1, kind="stable")]
    hits = {f"top_{k}": int(np.sum(np.any(ranked[:, :k] == y["test"][:, None], axis=1))) for k in (1, 3)}
    precision, recall, f1, _ = precision_recall_fscore_support(y["test"], ranked[:, 0], average="macro", zero_division=0)
    report = dict(hits=hits, count=len(test), accuracy=accuracy_score(y["test"], ranked[:, 0]),
                  macro_precision=precision, macro_recall=recall, macro_f1=f1,
                  agreed_top1=int(np.sum(ranked[:, 0] == archived["predictions"])),
                  runtime=runtime, quantization_backend=torch.backends.quantized.engine,
                  versions={p:version(p) for p in ("numpy","scipy","scikit-learn","torch","transformers","pyarrow")},
                  source_artifact_sha256=sha256((EXPERIMENT/"results/next8.json").read_bytes()).hexdigest(),
                  ranked_labels=ranked[:, :3].tolist())
    run.write_json(out / "top3.json", report)
    print({k:v for k,v in report.items() if k != "ranked_labels"}, flush=True)


if __name__ == "__main__":
    main()
