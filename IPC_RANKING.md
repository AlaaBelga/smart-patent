# IPC main-group ranking experiment

This independent Smart Patent extension tests how the offline index combines its definition matches. It keeps the same WIPO definition rows, TF-IDF cosine similarities, depth weights, group roll-up, thresholds and CSV tie order. Only the way each group receives a score changes.

## Development comparison

All methods ranked the same 2,000 English patent abstracts. A hit requires the recorded primary IPC main group to appear at rank one or among the first four suggestions. The selection rule maximizes top-four hits, then top-one hits, then uses the order below for a tie.

| Rule for scoring a group | Top 1 | Top 4 |
|---|---:|---:|
| Sum all qualifying definition scores (current) | 79/2,000 (3.95%) | 226/2,000 (11.30%) |
| Use only the strongest definition score | 46/2,000 (2.30%) | 140/2,000 (7.00%) |
| **Sum at most the three strongest definition scores** | **98/2,000 (4.90%)** | **233/2,000 (11.65%)** |

The winning rule added 19 top-one and seven top-four matches on development data. The experiment froze this rule before scoring the holdout. The application and API still default to summing all qualifying scores.

## Fresh holdout

On a previously unused public shard, the frozen rule ranked the primary group first for **117/3,000 (3.90%)** and put it in the top four for **304/3,000 (10.13%)**. The first holdout run scored the frozen rule. A later [paired comparison and error audit](IPC_RANKING_DIAGNOSTICS.md) also scored the current rule on exactly the same publications and verified the original prediction fingerprint.

The inputs had English, untruncated abstracts with 20 or more tokens and a unique recorded primary main group per publication. Full IPC-style group symbols were masked in the abstracts. Each sample kept one publication per family and normalized exact abstract. The holdout excludes families from the entire development source shard, selected development publications and normalized abstracts, and known IDs and available family IDs in earlier experiment manifests. There were zero overlapping family IDs, selected publication IDs, or selected normalized exact abstracts. Distinct families with paraphrased abstracts can still appear across splits.

The development sample comes from the first pinned Google Patents preview shard at revision `deff048976080397c8770a1ce3324425540f3bdd`. The holdout comes from row group 0 of `patents-publications-000000000001.parquet` in the public patents-publications snapshot at revision `4b67cee3bc34ec78f7d2173c227b6c827d038f20`. The earlier automotive expansion used row groups from shard 0 of this snapshot. The benchmark checks primary-code agreement for abstract-only inputs. Other plausible groups count as misses, and the result does not measure multilabel recall, eight-category automotive routing, or the full Streamlit suggestion workflow.

[Development scores and frozen selection](benchmarks/results/ipc_ranking_dev.json) · [Holdout counts, data hashes and overlap checks](benchmarks/results/ipc_ranking_test.json) · [Development source](https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/tree/deff048976080397c8770a1ce3324425540f3bdd) · [Holdout source](https://huggingface.co/datasets/labofsahil/patents-publications-dataset/tree/4b67cee3bc34ec78f7d2173c227b6c827d038f20)

## Reproduce

Run the commands from the repository root with Python 3.12, the packages in `requirements-api.txt`, PyArrow 24.0.0 and curl 7.84 or later.

```sh
python -m unittest discover -s tests -v
curl -fLsS -o ipc-dev.parquet \
  https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/resolve/deff048976080397c8770a1ce3324425540f3bdd/publications000000000000.parquet
python -m benchmarks.ipc_ranking dev ipc-dev.parquet --selection ipc-selection.json
python -m benchmarks.fetch_ipc_holdout ipc-holdout.parquet
python -m benchmarks.ipc_ranking test ipc-dev.parquet --selection ipc-selection.json --test-shard ipc-holdout.parquet
```

The fetcher downloads four columns from one row group via HTTPS byte ranges. The dev command requires a new selection path. The test command reconstructs and checks the development cohort, checks the overlap counts, and evaluates only the saved rule. The raw patent text is outside version control.
