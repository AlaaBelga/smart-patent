#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo 'Usage: run_lab.sh prepared-directory new-lab-directory yarn|local' >&2
  exit 2
fi
: "${JAVA_HOME:?Set JAVA_HOME to Java 17}"
: "${HADOOP_HOME:?Set HADOOP_HOME to Hadoop 3.5.0}"
base="$(cd "$(dirname "$0")/.." && pwd)"
prepared="$(cd "$1" && pwd)"
state="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$2")"
scheduler="$3"
export HADOOP_CONF_DIR="$state/conf" HADOOP_LOG_DIR="$state/logs" HADOOP_PID_DIR="$state/pids"
export HADOOP_PYTHON="$(command -v python3)"
hdfs="$HADOOP_HOME/bin/hdfs"
yarn="$HADOOP_HOME/bin/yarn"
python3 "$base/scripts/local_cluster.py" "$state" --scheduler "$scheduler"
cp "$HADOOP_HOME/etc/hadoop/log4j.properties" "$HADOOP_CONF_DIR/"
cleanup() {
  if [ "$scheduler" = yarn ]; then
    "$yarn" --daemon stop nodemanager || true
    "$yarn" --daemon stop resourcemanager || true
  fi
  "$hdfs" --daemon stop datanode || true
  "$hdfs" --daemon stop namenode || true
}
trap cleanup EXIT

"$hdfs" namenode -format -nonInteractive > "$state/format.log" 2>&1
"$hdfs" --daemon start namenode
"$hdfs" --daemon start datanode
ready=no
for _ in $(seq 1 45); do
  if "$hdfs" dfsadmin -report > "$state/hdfs-report.txt" 2> "$state/hdfs-health.log" &&
    grep -q 'Live datanodes (1)' "$state/hdfs-report.txt"; then
    ready=yes
    break
  fi
  sleep 1
done
[ "$ready" = yes ] || { echo 'HDFS DataNode did not register' >&2; exit 1; }
"$hdfs" dfsadmin -safemode wait
if [ "$scheduler" = yarn ]; then
  "$yarn" --daemon start resourcemanager
  "$yarn" --daemon start nodemanager
  ready=no
  for _ in $(seq 1 45); do
    if "$yarn" node -list > "$state/yarn-nodes.txt" 2> "$state/yarn-health.log" &&
      grep -Eq '^Total Nodes:[[:space:]]*1' "$state/yarn-nodes.txt"; then
      ready=yes
      break
    fi
    sleep 1
  done
  [ "$ready" = yes ] || { echo 'YARN NodeManager did not register' >&2; exit 1; }
fi
"$hdfs" dfs -mkdir /patents
"$hdfs" dfs -put "$prepared/input" /patents/
"$hdfs" fsck /patents/input -files -blocks > "$state/hdfs-fsck.txt"
python3 - "$base" "$state" <<'PY'
from pathlib import Path
from subprocess import run
from time import perf_counter
import json
import sys

base, state = map(Path, sys.argv[1:])
with (state / "jobs.log").open("w") as log:
    start = perf_counter()
    run(["bash", str(base / "scripts/run_jobs.sh"), "/patents/input", "/patents/results"],
        stdout=log, stderr=log, check=True)
    (state / "timing.json").write_text(json.dumps({"two_job_elapsed_seconds": perf_counter() - start}) + "\n")
PY
"$hdfs" dfs -get /patents/results "$state/export"
python3 "$base/scripts/verify.py" "$prepared/input" "$state/export" > "$state/parity.json"
cat "$state/timing.json" "$state/parity.json"
