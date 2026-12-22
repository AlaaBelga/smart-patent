#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo 'Usage: run_jobs.sh /staged-hdfs-input /new-hdfs-output-root' >&2
  exit 2
fi
: "${HADOOP_HOME:?Set HADOOP_HOME}"
base="$(cd "$(dirname "$0")/.." && pwd)"
streaming="$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.5.0.jar"
hadoop="$HADOOP_HOME/bin/hadoop"
hdfs="$HADOOP_HOME/bin/hdfs"
python_bin="${HADOOP_PYTHON:-python3}"
input="$1"
out="$2"

"$hdfs" dfs -mkdir "$out"
"$hadoop" jar "$streaming" \
  -D mapreduce.job.name=patent-validation-and-deduplication \
  -D mapreduce.job.reduces=2 \
  -files "$base/jobs/analytics.py" \
  -input "$input" -output "$out/publications" \
  -mapper "$python_bin analytics.py validate" \
  -reducer "$python_bin analytics.py deduplicate"

"$hadoop" jar "$streaming" \
  -D mapreduce.job.name=patent-annual-ipc-counts \
  -D mapreduce.job.reduces=2 \
  -files "$base/jobs/analytics.py" \
  -input "$out/publications" -output "$out/ipc_counts" \
  -mapper "$python_bin analytics.py aggregate" \
  -combiner "$python_bin analytics.py sum" \
  -reducer "$python_bin analytics.py sum"
