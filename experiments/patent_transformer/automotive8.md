# Automotive routing benchmark

Run from experiments/patent_transformer with the Python dependencies from requirements.txt and CPU PyTorch 2.8.0.

    OPENBLAS_NUM_THREADS=2 python automotive8.py --cache /tmp/inputs --output /tmp/auto8 --threads 2

The 49 source files come from the pinned Google Patents preview in run.py. A local model directory can be supplied with --model-dir. The script checks the local weight digest. Run with a fresh output directory. The saved local run used six threads.

The eight labels are operational groupings derived from the first IPC symbol. The groups dictionary documents exactly which subclasses and main groups qualify. For example, EV covers vehicle-specific electrical propulsion and charging, and excludes generic battery chemistry. Body and manufacturing covers selected body and assembly symbols. Electronics includes optical viewing and lighting. These IPC groups may also cover non-road vehicles. This evaluation assumes an in-scope publication and a single primary label. It does not measure exact IPC prediction, identify out-of-scope documents, or validate engineering team routing decisions.

Only English titles and abstracts are model inputs. Family IDs and shared publication IDs link related records before splitting. Exact and near-duplicate abstracts are grouped by run.py using a token trigram Jaccard threshold of 0.80. One example is kept per component. Families observed in the earlier 21 shards or before the checkpoint cutoff are assigned to training. Among the remaining 226 records, the seeded stratified split reserves 40% for testing, 20% for development and 40% for training, subject to rounding. The previous broad IPC benchmark is a separate task.

Each strategy compares TF-IDF, frozen quantized PatentSBERTa embeddings and their normalized concatenation at three values of C. The training-only oversampler replicates minority examples up to the largest class size. The other treatments use no weights, square-root inverse-frequency weights or balanced inverse-frequency weights. Choose the best configuration per strategy and overall by the lower of validation accuracy and macro F1, then macro F1 and accuracy. Test results compare these four prespecified finalists. The validation winner is the primary estimate. All eight classes contribute equally to macro F1.

In the JSON, each manifest row holds the publication ID, primary IPC symbol and derived category. Predictions follow test manifest order. Confusion matrix rows are actual categories and columns are predictions, both in labels order. Tiny class counts limit the precision of category estimates.
