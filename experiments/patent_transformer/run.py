"""Train and evaluate a patent-specific transformer on real patent abstracts."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import os
import re
import unicodedata
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import SVC

DATASET = "nbettencourt/google-patents-data-preview"
DATA_REVISION = "deff048976080397c8770a1ce3324425540f3bdd"
MODEL = "AI-Growth-Lab/PatentSBERTa"
MODEL_REVISION = "3ff1d553c861d8f5bfd902333d97fc95eb6b4c8f"
# The weight file already existed on 2021-10-16. Use a more conservative cutoff.
CHECKPOINT_CUTOFF = 20220302
CHECKPOINT_SHA256 = "930ede681b57524638b5934abc9098988431b387c0e2674ce1859a4e427fd0a5"
SEED = 42
SECTIONS = list("ABCDEFGH")
COLUMNS = [
    "publication_number", "family_id", "priority_date", "publication_date",
    "title_localized", "abstract_localized", "ipc",
]
IPC = re.compile(r"^([A-H]\d{2}[A-Z])(\d+)/\d+$")
INLINE_CODE = re.compile(r"\b[A-HY]\d{2}[A-Z](?:\s*\d+\s*/\s*\d+)?\b", re.I)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def english(entries):
    for entry in entries:
        if entry["language"] == "en" and entry["text"] and not entry["truncated"]:
            return " ".join(entry["text"].split())
    return ""


def normalized_words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def read_patents(cache, shard_count):
    rows, source_hashes, rejects = [], {}, Counter()
    older_families = set()
    for index in range(shard_count):
        filename = f"publications{index:012d}.parquet"
        shard = cache / filename
        if not shard.exists():
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REVISION}/{filename}"
            part = shard.with_suffix(".part")
            urlretrieve(url, part)
            part.replace(shard)
        with shard.open("rb") as stream:
            source_hashes[filename] = file_digest(stream, "sha256").hexdigest()
        for batch in pq.ParquetFile(shard).iter_batches(columns=COLUMNS, batch_size=2048):
            for record in batch.to_pylist():
                priority = record["priority_date"] or 0
                publication = record["publication_date"] or 0
                if record["family_id"] and (0 < priority <= CHECKPOINT_CUTOFF or 0 < publication <= CHECKPOINT_CUTOFF):
                    older_families.add(record["family_id"])
                if not CHECKPOINT_CUTOFF < priority <= publication or not record["family_id"] or not record["publication_number"]:
                    rejects["missing_identifier_or_pre_checkpoint_priority"] += 1
                    continue
                codes = {item["code"] for item in record["ipc"] if item["first"] and item["code"]}
                code = next(iter(codes)) if len(codes) == 1 else ""
                match = IPC.fullmatch("".join(code.split()))
                if not match:
                    rejects["missing_or_ambiguous_primary_ipc"] += 1
                    continue
                title = INLINE_CODE.sub(" ", english(record["title_localized"])).strip()
                abstract = INLINE_CODE.sub(" ", english(record["abstract_localized"])).strip()
                if not title or len(normalized_words(abstract)) < 20:
                    rejects["missing_or_short_english_text"] += 1
                    continue
                rows.append({
                    "id": record["publication_number"],
                    "family": record["family_id"],
                    "priority": priority,
                    "publication": publication,
                    "label": match[1][0],
                    "text": f"{title}. {abstract}",
                    "abstract": abstract,
                })
    eligible = [row for row in rows if row["family"] not in older_families]
    rejects["observed_pre_checkpoint_family"] = len(rows) - len(eligible)
    return eligible, source_hashes, dict(rejects)


def duplicate_components(rows):
    """Link shared family IDs, publication IDs and abstracts with Jaccard >= 0.80."""
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left, right):
        parents[root(left)] = root(right)

    first_seen = {}
    shingle_sets = []
    for index, row in enumerate(rows):
        tokens = normalized_words(row["abstract"])
        shingle_sets.append(set(zip(tokens, tokens[1:], tokens[2:])))
        for key in (("family", row["family"]), ("publication", row["id"]), ("abstract", tuple(tokens))):
            join(index, first_seen.setdefault(key, index))

    # Jaccard prefix filter. Every pair above threshold shares a prefix token.
    frequencies = Counter(token for shingles in shingle_sets for token in shingles)
    postings = defaultdict(list)
    for index, shingles in enumerate(shingle_sets):
        prefix_size = len(shingles) - (4 * len(shingles) + 4) // 5 + 1
        prefix = sorted(shingles, key=lambda token: (frequencies[token], token))[:prefix_size]
        candidates = {other for token in prefix for other in postings[token]}
        for other in candidates:
            if root(index) == root(other):
                continue
            intersection = len(shingles & shingle_sets[other])
            union = len(shingles) + len(shingle_sets[other]) - intersection
            if 5 * intersection >= 4 * union:
                join(index, other)
        for token in prefix:
            postings[token].append(index)

    first_in_component = {}
    for index, row in enumerate(rows):
        first_in_component.setdefault(root(index), row)
    return list(first_in_component.values())


def split_patents(rows):
    rows.sort(key=lambda row: (row["publication"], row["id"], row["text"], row["label"]))
    unique = duplicate_components(rows)
    labels = [row["label"] for row in unique]
    train, rest = train_test_split(np.arange(len(unique)), test_size=0.30, stratify=labels, random_state=SEED)
    dev, test = train_test_split(rest, test_size=0.50, stratify=np.asarray(labels)[rest], random_state=SEED)
    splits = {name: [unique[i] for i in ids] for name, ids in zip(("train", "dev", "test"), (train, dev, test))}
    for name, subset in splits.items():
        if set(row["label"] for row in subset) != set(SECTIONS):
            raise ValueError(f"{name} is missing IPC sections. Increase the shard count before evaluating.")
    return splits


def metrics(actual, predictions):
    return {
        "accuracy": accuracy_score(actual, predictions),
        "macro_f1": f1_score(actual, predictions, labels=SECTIONS, average="macro", zero_division=0),
    }


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_encoder(args, quantize):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = str(args.model_dir) if args.model_dir else MODEL
    options = {"local_files_only": True} if args.model_dir else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(reference, **options)
    encoder = AutoModel.from_pretrained(reference, **options).eval().to(device)
    if quantize:
        if device != "cpu":
            raise ValueError("--quantize is supported for CPU inference only.")
        encoder = torch.ao.quantization.quantize_dynamic(encoder, {torch.nn.Linear}, dtype=torch.qint8)
    if args.model_dir:
        with (args.model_dir / "pytorch_model.bin").open("rb") as stream:
            local_hash = file_digest(stream, "sha256").hexdigest()
        if local_hash != CHECKPOINT_SHA256:
            raise ValueError("Local weights do not match the pinned PatentSBERTa checkpoint.")
    else:
        local_hash = None

    return encoder, tokenizer, device, local_hash


def embed(splits, args, output):
    import torch

    encoder, tokenizer, device, local_hash = load_encoder(args, args.quantize)
    encoder.requires_grad_(False)

    def vectors(name):
        rows = splits[name]
        texts = [row["text"] for row in rows]
        key = sha256(json.dumps([texts, MODEL_REVISION, local_hash, args.max_length, args.quantize, device]).encode()).hexdigest()
        cache = output / f"{name}-{key}.npy"
        if cache.exists():
            return np.load(cache, allow_pickle=False)
        vector_chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), args.batch_size):
                batch = tokenizer(
                    texts[start:start + args.batch_size], truncation=True, padding=True,
                    max_length=args.max_length, return_tensors="pt",
                ).to(device)
                hidden = encoder(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                vector_chunks.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
                if start % (args.batch_size * 25) == 0:
                    print(f"Embedding {name}: {start}/{len(texts)}", flush=True)
        result = np.concatenate(vector_chunks)
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, result, allow_pickle=False)
        temporary.replace(cache)
        return result

    return vectors, {"device": device, "local_checkpoint_sha256": local_hash}


def fine_tune(args, train_rows, dev_rows, sections):
    import torch

    encoder, tokenizer, device, _ = load_encoder(args, quantize=False)
    encoder.requires_grad_(False)
    for layer in encoder.encoder.layer[-args.fine_tune_layers:]:
        layer.requires_grad_(True)
    head = torch.nn.Linear(encoder.config.hidden_size, len(sections)).to(device)
    label_ids = {section: i for i, section in enumerate(sections)}
    counts = Counter(row["label"] for row in train_rows)
    weights = torch.tensor([counts[section] ** -0.5 for section in sections], device=device)
    optimizer = torch.optim.AdamW([
        {"params": [parameter for parameter in encoder.parameters() if parameter.requires_grad], "lr": 2e-5},
        {"params": head.parameters(), "lr": 5e-4},
    ])
    rng = np.random.default_rng(SEED)

    def batches(rows):
        for start in range(0, len(rows), args.batch_size):
            yield rows[start:start + args.batch_size]

    def logits(rows):
        batch = tokenizer(
            [row["text"] for row in rows], padding=True, truncation=True,
            max_length=args.max_length, return_tensors="pt",
        ).to(device)
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return head(pooled)

    def predict(rows):
        encoder.eval()
        with torch.inference_mode():
            return np.concatenate([logits(batch).softmax(1).cpu().numpy() for batch in batches(rows)])

    best_key, best_state, history = (-1, -1), None, []
    labels = [row["label"] for row in dev_rows]
    for epoch in range(1, args.fine_tune_epochs + 1):
        encoder.train()
        for batch in batches([train_rows[i] for i in rng.permutation(len(train_rows))]):
            optimizer.zero_grad(set_to_none=True)
            targets = torch.tensor([label_ids[row["label"]] for row in batch], device=device)
            loss = torch.nn.functional.cross_entropy(logits(batch), targets, weight=weights)
            loss.backward()
            optimizer.step()
        probabilities = predict(dev_rows)
        score = metrics(labels, sections[probabilities.argmax(1)])
        history.append({"epoch": epoch, **score})
        print(f"Fine-tune epoch {epoch}: {score}", flush=True)
        key = (min(score.values()), score["macro_f1"])
        if key > best_key:
            best_key = key
            best_state = (
                {name: param.detach().cpu().clone() for name, param in encoder.named_parameters() if param.requires_grad},
                {name: param.detach().cpu().clone() for name, param in head.state_dict().items()},
            )
    with torch.no_grad():
        for name, param in encoder.named_parameters():
            if name in best_state[0]:
                param.copy_(best_state[0][name])
    head.load_state_dict(best_state[1])
    return predict, history


def train(args, splits, results):
    train_rows, dev_rows = splits["train"], splits["dev"]
    train_text = [row["text"] for row in train_rows]
    y_train = [row["label"] for row in train_rows]
    dev_text = [row["text"] for row in dev_rows]
    y_dev = [row["label"] for row in dev_rows]

    tfidf = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80_000,
                                 sublinear_tf=True, dtype=np.float32)),
    ])
    lexical = LogisticRegression(C=5, class_weight="balanced", max_iter=500)
    lexical.fit(tfidf.fit_transform(train_text), y_train)
    lexical_dev = lexical.predict_proba(tfidf.transform(dev_text))
    sections = lexical.classes_
    results["validation_benchmark_tfidf"] = metrics(y_dev, sections[lexical_dev.argmax(1)])
    write_json(args.output / "results.json", results)
    vectors, runtime = embed(splits, args, args.output)
    results["runtime"].update(runtime)
    x_train, x_dev = vectors("train"), vectors("dev")
    trials, fitted = [], {}
    for c in (0.3, 3, 30):
        for weighting in (None, "balanced"):
            name = f"logistic-c{c}-weight-{weighting}"
            fitted[name] = LogisticRegression(C=c, class_weight=weighting, max_iter=500)
    for c in (1, 5, 20):
        name = f"rbf-c{c}"
        fitted[name] = SVC(C=c, class_weight="balanced", probability=True, random_state=SEED)
    predictors, dev_probabilities = {}, {}
    for name, classifier in fitted.items():
        classifier.fit(x_train, y_train)
        if not np.array_equal(classifier.classes_, sections):
            raise ValueError("Unexpected class order")
        predictors[name] = classifier.predict_proba
        dev_probabilities[name] = classifier.predict_proba(x_dev)
    tuned_predictor = None
    if args.fine_tune_epochs:
        tuned_predictor, history = fine_tune(args, train_rows, dev_rows, sections)
        results["fine_tuning"] = history
        dev_probabilities["fine-tuned"] = tuned_predictor(dev_rows)

    for name, transformer_dev in dev_probabilities.items():
        for transformer_weight in (1, 0.75, 0.5, 0.25):
            probabilities = transformer_weight * transformer_dev + (1 - transformer_weight) * lexical_dev
            trials.append({"classifier": name, "transformer_weight": transformer_weight,
                           **metrics(y_dev, sections[probabilities.argmax(1)])})
    selected = max(trials, key=lambda trial: (min(trial["accuracy"], trial["macro_f1"]),
                                               trial["macro_f1"], trial["accuracy"]))
    results.update(validation_trials=trials, selected_on_validation=selected)
    transformer_weight = selected["transformer_weight"]
    if args.final_test:
        results["status"] = "final_test_started"
        write_json(args.output / "results.json", results)
        test_rows = splits["test"]
        if selected["classifier"] == "fine-tuned":
            transformer_test = tuned_predictor(test_rows)
        else:
            transformer_test = predictors[selected["classifier"]](vectors("test"))
        test_probabilities = transformer_weight * transformer_test
        if transformer_weight < 1:
            lexical_test = lexical.predict_proba(tfidf.transform([row["text"] for row in test_rows]))
            test_probabilities += (1 - transformer_weight) * lexical_test
        predictions = sections[test_probabilities.argmax(1)]
        actual = [row["label"] for row in test_rows]
        score = metrics(actual, predictions)
        results.update(
            status="final_test_completed",
            test=score,
            target_met=min(score.values()) >= 0.85,
            test_per_class=classification_report(actual, predictions, labels=SECTIONS, output_dict=True, zero_division=0),
            test_confusion_matrix=confusion_matrix(actual, predictions, labels=SECTIONS).tolist(),
        )
    else:
        results["status"] = "validation_completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, choices=range(1, 50), default=16)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--max-length", type=int, choices=(96, 128, 192, 256), default=128)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--fine-tune-epochs", type=int, choices=range(0, 11), default=0)
    parser.add_argument("--fine-tune-layers", type=int, choices=range(1, 13), default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.prepare_only and args.final_test:
        parser.error("--prepare-only and --final-test are mutually exclusive")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    results_file = args.output / "results.json"
    if results_file.exists():
        previous = json.loads(results_file.read_text(encoding="utf-8"))
        if previous["status"].startswith("final_test"):
            parser.error("Results directory is locked by a final-test attempt.")

    rows, source_hashes, rejects = read_patents(args.cache, args.shards)
    splits = split_patents(rows)
    manifest = {name: [row["id"] for row in subset] for name, subset in splits.items()}
    write_json(args.output / "split_manifest.json", manifest)
    results = {
        "status": "split_verified",
        "task": "English title plus abstract to first IPC section (A-H)",
        "dataset": DATASET, "dataset_revision": DATA_REVISION, "shard_sha256": source_hashes,
        "model": MODEL, "model_revision": MODEL_REVISION, "checkpoint_priority_cutoff": CHECKPOINT_CUTOFF,
        "seed": SEED, "sections": SECTIONS, "filters": rejects,
        "eligible_before_deduplication": len(rows),
        "removed_family_or_text_duplicates": len(rows) - sum(map(len, splits.values())),
        "split_support": {name: dict(sorted(Counter(row["label"] for row in subset).items()))
                          for name, subset in splits.items()},
        "runtime": {
            "codespaces": os.environ.get("CODESPACES") == "true",
            "versions": {package: version(package) for package in ("scikit-learn", "pyarrow", "torch", "transformers")},
            "max_length": args.max_length, "quantized": args.quantize, "threads": args.threads,
            "fine_tune_epochs": args.fine_tune_epochs, "fine_tune_layers": args.fine_tune_layers,
        },
    }
    write_json(results_file, results)
    if not args.prepare_only:
        train(args, splits, results)
        write_json(results_file, results)
    print(results["status"], results.get("test", results.get("selected_on_validation", results["split_support"])), flush=True)


if __name__ == "__main__":
    main()
