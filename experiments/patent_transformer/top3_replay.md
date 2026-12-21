# Automotive top-three replay

The original `results/next8.json` contains one predicted label per patent. This replay recovers the exact train and holdout manifests from the pinned public files listed in [expansion.md](expansion.md), reloads the pinned PatentSBERTa checkpoint, and refits only the two components selected in the archived run. It uses the saved 30/70 blend, the original text processing and token settings, and CPU QNNPACK quantization. No model settings were selected using the holdout. The eight labels are primary IPC-derived automotive routing categories.

| Metric | Replay |
|---|---:|
| Top-one accuracy | 209/256 (81.64%) |
| Top-three accuracy | 249/256 (97.27%) |
| Macro precision | 79.34% |
| Macro recall | 80.69% |
| Macro F1 | 0.7980 |
| Top-one predictions agreeing with the archive | 239/256 |

The archived run scored 206/256 at top one. The replay used the same holdout patents and checkpoint but produced different first choices for 17 patents. The top-three estimate is for this replay. Its top-one and macro results are reported together in [the replay artifact](results/next8_top3_replay.json), which lists the three ranked labels in original manifest order.

Reproduce from the experiment directory with the pinned requirements and the source cache described in [expansion.md](expansion.md). Use `--model-dir` with the verified checkpoint file and tokenizer assets. The output directory holds the embedding cache and the top-three report.

```sh
OPENBLAS_NUM_THREADS=2 USE_TF=0 python replay_next8_top3.py \
  --cache /path/to/preview-cache --extra /path/to/projected-row-groups \
  --model-dir /path/to/pinned-checkpoint --output /path/to/replay-output
```
