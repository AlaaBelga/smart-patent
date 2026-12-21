# Parent IPC titles in TF-IDF

The experiment prepends the official IPC 2026.01 main-group title to each definition in that group, unless the definition already equals the title. It reads 7,668 parent titles from the raw WIPO title lists. Each arm fits TF-IDF on its own index text. Both arms use the same rows and IPC codes, cosine similarity, depth weighting, cutoff, sum aggregation and tie order. The benchmark extends the ranked output to 50 groups. It does not change the API response size or default ranking.

| Cohort | Index | Top 1 | Top 4 | Top 50 |
|---|---|---:|---:|---:|
| Development, 2,000 patents | Current | 79 (3.95%) | 226 (11.30%) | 767 (38.35%) |
| Development, 2,000 patents | With parent titles | 66 (3.30%) | 176 (8.80%) | 669 (33.45%) |
| Fresh test, 3,000 patents | Current | 137 (4.57%) | 335 (11.17%) | 1,028 (34.27%) |
| Fresh test, 3,000 patents | With parent titles | 105 (3.50%) | 269 (8.97%) | 948 (31.60%) |

Both rules were fixed after development and before holdout scoring. Each hit means that the recorded primary IPC main group appeared within the cutoff. The test uses row group 1 of the pinned public shard used for the previous experiment, which examined only row group 0. It excludes all known families and publication IDs in the prior development and holdout source rows, plus normalized exact abstracts from the earlier selected cohorts. All measured overlap counts were zero. Historical primary labels are unchanged.

Prepending the parent title reduced recall at all three cutoffs on both cohorts. It reduced fresh top-50 recall by 80 hits, so the drop was visible before limiting the response to four candidates. Repeating parent titles on many child rows changes both TF-IDF weights and the evidence counted by sum aggregation. This benchmark measures their combined effect.

## Reproduce

Use the pinned development shard and previous holdout file from the [original experiment](IPC_RANKING.md). Run these commands from the repository root.

```sh
python -m benchmarks.ipc_parent_titles dev ipc-dev.parquet
python -m benchmarks.fetch_ipc_holdout ipc-parent-fresh.parquet --row-group 1
python -m benchmarks.ipc_parent_titles test ipc-dev.parquet \
  --previous-shard ipc-holdout.parquet --fresh-shard ipc-parent-fresh.parquet
python -m unittest discover -s tests -v
```

[Development counts and hashes](benchmarks/results/ipc_parent_titles_dev.json) · [Test counts, hashes and overlap checks](benchmarks/results/ipc_parent_titles_test.json)
