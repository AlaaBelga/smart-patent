# IPC holdout comparison and error analysis

This follow-up scored both fixed rules on the same 3,000-patent family-disjoint holdout. The cohort fingerprint and the full prediction fingerprint for the strongest-three rule matched the original run. Each hit requires an exact match to the recorded primary IPC main group.

| Ranking rule | Top 1 | Top 4 |
|---|---:|---:|
| Current rule, sum all qualifying scores | 128/3,000 (4.27%) | 327/3,000 (10.90%) |
| Sum the three strongest scores | 117/3,000 (3.90%) | 304/3,000 (10.13%) |
| Current rule lead | 11 hits (0.37 percentage points) | 23 hits (0.77 percentage points) |

At top four, both rules hit 186 cases. Only the current rule hit in 141 cases, and only strongest-three hit in 118. Both missed 2,555. The strongest-three rule's small development lead reversed on this holdout. The existing API and Streamlit still use the current ranking.

## Why both missed

Each shared top-four miss was assigned to its first applicable category.

| Reason | Patents | Share of shared misses |
|---|---:|---:|
| Correct group had a qualifying score but ranked fifth or lower under both rules | 2,130 | 83.4% |
| Correct group was indexed but had zero positive TF-IDF similarity | 251 | 9.8% |
| Correct group was absent from the index | 124 | 4.9% |
| Correct group had a positive score, but every match was at or below the 0.01 threshold | 50 | 2.0% |

**Short definition fragments can outrank the actual invention.** For the gas purification patent CN-204073822-U, both rules ranked the recorded group `B01D 53/00` fifteenth. The current rule put a high-voltage switch group first, helped by 34 qualifying definitions against 14 for the recorded group. Strongest-three put a metal-powder additive manufacturing group first, whose best matching definition was the fragment “of gas.” A lexical match to a component or material can dominate even when the parent title describes a different technical purpose.

**Summing every match favors groups with more matching definitions.** Among cases in which the target qualified but missed the top four, the median current-rule leader had 30 qualifying definitions versus five for the recorded group. Under strongest-three, the respective medians were eight and five, but the leader had a stronger single match than the recorded group in 2,223 of 2,271 such misses. These are observed patterns in the misses. The change in aggregation alone did not solve the mismatch between abstract wording and IPC definitions.

**Some labels cannot be returned by this edition of the index.** Of the 124 absent-label cases, 78 used the semiconductor subclass `H01L`, including 26 labeled `H01L 21/00`. IPC 2025.01 lists that group, and IPC 2026.01, used by the bundled definitions, marks its subclass `H01L` as deleted. These cases fail exact-match evaluation regardless of how the available groups are ranked. [WIPO IPC 2025.01, section H](https://www.wipo.int/classifications/data/ipc/ITSupport_and_download_area/20250101/pdf/scheme/full_ipc/en/ipc_en_h_full_ipc_20250101.pdf#page=45) · [WIPO IPC 2026.01 revision view](https://ipcpub.wipo.int/?notion=scheme&symbol=H01B0011220000&version=20260101)

**Primary-group hits measure only one assigned label.** Among top-four misses, the current rule returned another IPC main group actually assigned to the patent in 185 cases, and strongest-three did so in 189. These are still misses under the fixed primary-label metric. The results JSON also records how often a suggestion landed in the same subclass or section.

The measured bottleneck is ranking among qualifying groups. Fixing all absent labels or lowering the cutoff alone could address only a minority of the shared misses. A follow-up evaluation can compare edition-aligned labels and definitions enriched with parent titles on development data, with a separate uninspected test cohort.

## Reproduce

Use the two Parquet files from [the original ranking experiment](IPC_RANKING.md), then run from the repository root.

```sh
python -m benchmarks.ipc_ranking_diagnostics ipc-dev.parquet ipc-holdout.parquet
python -m unittest discover -s tests -v
```

[Raw counts, paired outcomes and public case examples](benchmarks/results/ipc_ranking_diagnostics.json)
