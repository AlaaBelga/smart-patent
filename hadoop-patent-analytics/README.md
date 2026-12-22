# Patent IPC trends with HDFS and MapReduce

Smart Patent analytics extension using public Google Patents records. The classification pipeline predicts IPC groups from abstracts. This Hadoop pipeline builds annual counts using the IPC groups recorded in public patent data.

## Pipeline

1. Project publication ID, publication date and primary IPC codes from pinned Parquet shards into eight JSONL partitions. Record each source checksum and row count.
2. Upload the partitions to HDFS and inspect their block placement with `hdfs fsck`.
3. Run a Hadoop Streaming validation and deduplication job. The mapper rejects malformed rows, invalid IDs or dates, and missing, invalid or ambiguous primary IPC codes. It rolls subgroup codes up to main groups. The reducer emits one row per publication, collapses duplicate year/main-group values and excludes conflicting publications.
4. Run a second MapReduce job to count publications by year and IPC section and by year and IPC main group. The combiner sums counts before shuffle. The reducer writes final counts to HDFS.
5. Export both stages and independently compare every publication and aggregate with a Python reference reading the same inputs.

A key like `2024|group|B60L53/00` counts eligible publications in that main group and publication year. Section counts roll these groups up. Groups use the classifications in the source preview, so year-to-year totals describe the preview sample.

## Measured run

Hadoop 3.5.0 ran both MapReduce jobs through YARN on one Apple M2 Mac with 16 GB RAM, one DataNode and one NodeManager. All eight HDFS input blocks were healthy at replication factor one.

| Metric | Measured result |
|---|---:|
| Source shards | 49 |
| Input publication rows | 340,757 |
| Excluded rows | 84,337 |
| Validated unique publications | 256,420 |
| Annual section and main-group counts | 80,261 |
| Main groups represented | 6,140 |
| Combiner input → output records | 512,840 → 107,864 |
| Reduction in aggregation records before shuffle | 78.97% |
| Elapsed time for both jobs | 36.21 s |
| Pipeline throughput from staged input | 9,411 input rows/s |
| Comparison with independent Python reference | Exact match for every publication and count |

The elapsed time includes job submission and execution. It excludes data download, Parquet projection, HDFS upload, cluster startup, result export and the independent parity check. The combiner figure measures record reduction within the aggregation job. The timings come from a single-machine lab run.

The source run had no duplicate eligible publications. The fixture suite separately verifies duplicate collapse and exclusion of conflicting year/main-group assignments. Most public input exclusions were missing primary IPC (77,971), followed by ambiguous primary IPC (3,837), invalid dates (2,238) and invalid primary IPC codes (291).

[Raw Hadoop counters and parity](results/benchmark.json) · [Source manifest](results/input_manifest.json) · [Annual counts by IPC section](results/ipc_section_year.tsv)

## Run the lab

Use Java 17, Apache Hadoop 3.5.0, Python 3.12 and PyArrow. Download the Hadoop binary and verify its published checksum. The runner creates its own configuration and storage directories and binds the HDFS and YARN control endpoints to loopback. Hadoop Streaming on YARN uses Hadoop’s default wildcard binding for the shuffle service on port 18080. Give it a new output directory each time. The exit trap shuts down the daemons started for the run. The local lab uses one NameNode, one DataNode and, in YARN mode, one ResourceManager and one NodeManager. Use a separate machine or stop a conflicting local service if any configured port is occupied.

The benchmark uses the 49 Parquet files `publications000000000000.parquet` through `publications000000000048.parquet` from the pinned preview. Download all 49 to a local cache, or choose a subset for a quick exercise. Input versions and hashes for the recorded run are in `results/input_manifest.json`.

```bash
export JAVA_HOME=/path/to/java17
export HADOOP_HOME=/path/to/hadoop-3.5.0
python3 -m pip install pyarrow==24.0.0
python3 -m unittest discover -s tests -v

# Set this directory to an empty cache or an existing pinned copy.
mkdir -p patent-cache
source='https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/resolve/deff048976080397c8770a1ce3324425540f3bdd'
for i in $(seq 0 48); do
  shard="$(printf 'publications%012d.parquet' "$i")"
  if [ ! -f "patent-cache/$shard" ]; then
    curl -fLsS --retry 2 "$source/$shard" -o "patent-cache/$shard.partial" &&
      mv "patent-cache/$shard.partial" "patent-cache/$shard" || exit 1
  fi
done

python3 scripts/prepare.py prepared patent-cache/publications*.parquet
bash scripts/run_lab.sh prepared lab-yarn yarn
python3 scripts/summarize_run.py prepared lab-yarn reproduced-results
```

For a smaller check, use a single Parquet shard with `--parts 2`. The runner also accepts `local` for the MapReduce LocalJobRunner against real HDFS. The measured scheduler is identified in the benchmark results. YARN uses the workspace for temporary data and requires at least 1 GiB free.

After the run, `lab-yarn/export/publications` contains the validated publication records and `lab-yarn/export/ipc_counts` contains the annual aggregates. The run directory retains HDFS block inspection, YARN node inventory, timing, job counters and parity reports.

[Apache Hadoop 3.5.0](https://hadoop.apache.org/docs/r3.5.0/) · [Pinned Google Patents preview](https://huggingface.co/datasets/nbettencourt/google-patents-data-preview/tree/deff048976080397c8770a1ce3324425540f3bdd)
