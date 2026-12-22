# PatentSBERTa IPC section experiment

This standalone experiment predicts the primary IPC section (A–H) from the English title and abstract of a real patent publication. The application's existing classifier predicts IPC main groups from IPC definition text. This benchmark works at section level and measures a different task.

## Run in GitHub Codespaces

Open this branch in Codespaces and run these commands from the repository root with Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/patent_transformer/requirements.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4

python experiments/patent_transformer/run.py \
  --cache /tmp/smart-patent-inputs --output /tmp/smart-patent-run \
  --max-length 96 --threads 4 --quantize
```

Add `--fine-tune-epochs 2` to compare a supervised transformer against the frozen encoder. Fine-tuning uses full precision, including when the frozen encoder uses CPU quantization. All classification heads and TF-IDF features use training examples only. The default 16 shards require roughly 0.5 GB of disk space, with approximately 0.42 GB for the checkpoint. Training duration depends on Codespaces CPU and machine size.

Select the experiment settings from development scores, then repeat the selected command with `--final-test` and archive the emitted `results.json` and `split_manifest.json`. The final test scores the selected candidate once. Choose any additional architecture or hyperparameter trials using development data before opening the test set. Keep another untouched test cohort if you need to iterate after reviewing final results.

## Dataset and evaluation

- The input is a pinned public [Google Patents preview](https://huggingface.co/datasets/nbettencourt/google-patents-data-preview). Defaults use shards 0–15 in the supplied file ordering. The manifest and input hashes record the exact sample. The dataset includes English translations and is a preview sample.
- A row must have a unique first IPC code, a family ID, a publication number, and enough English text. Input text contains the title and abstract, with literal IPC/CPC-like strings masked. All eight sections are scored, including the least common section. No labels are discarded to boost the score.
- Eligible priority dates follow March 2, 2022, a conservative cutoff after publication of the exact weights for [PatentSBERTa](https://huggingface.co/AI-Growth-Lab/PatentSBERTa). Any observed family with an older published or priority date is excluded. This reduces the chance of exposure during pretraining. It cannot audit the entire original training corpus or unrecorded family links.
- Shared publication IDs, family IDs, exact abstracts, and abstracts with token-trigram Jaccard similarity of at least 0.80 are joined transitively before splitting. The first eligible publication in each component is retained. The deterministic stratified split is 70% train, 15% development, and 15% test.
- The frozen PatentSBERTa encoder uses attention-masked mean pooling and normalized embeddings. Validation compares logistic regression, RBF SVM, and probability blends with a word/character TF-IDF model. The optional supervised classifier fine-tunes the last encoder layers and selects its epoch by validation scores. The final candidate maximizes the lower of validation accuracy and macro F1, with macro F1 breaking ties.
- The 85% threshold applies to both held-out accuracy and macro F1. The results JSON includes validation trials, class support, environment information, and final per-class metrics and confusion matrix when testing is enabled.
