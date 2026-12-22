"""Create the portfolio metrics report from the completed Hadoop lab artifacts."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import re

from verify import read_outputs

COUNTERS = (
    "Launched map tasks", "Launched reduce tasks", "Data-local map tasks",
    "Map input records", "Map output records", "Combine input records", "Combine output records",
    "Reduce input groups", "Reduce input records", "Reduce output records", "Reduce shuffle bytes",
    "Failed Shuffles", "HDFS: Number of bytes read", "HDFS: Number of bytes written",
)


def job_metrics(log, output):
    section = log.split(f"Output directory: /patents/results/{output}", 1)[0]
    start = re.search(r"^(.+?) INFO mapreduce.Job: Running job: (\S+)", section, re.M)
    end = re.search(r"^(.+?) INFO mapreduce.Job: Job (\S+) completed successfully", section, re.M)
    if not start or not end or start[2] != end[2]:
        raise ValueError(f"Missing successful Hadoop job evidence for {output}")
    timestamps = [datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f") for match in (start, end)]
    counters = {}
    for key in COUNTERS:
        match = re.search(r"^\s*" + re.escape(key) + r"\s*=(\d+)\s*$", section, re.M)
        if match is None:
            raise ValueError(f"Missing Hadoop counter: {key}")
        counters[key] = int(match[1])
    return {"job_id": start[2], "job_tracking_seconds": (timestamps[1] - timestamps[0]).total_seconds(),
            "counters": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("lab", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    parity = json.loads((args.lab / "parity.json").read_text())
    timing = json.loads((args.lab / "timing.json").read_text())
    lines = (args.lab / "jobs.log").read_text()
    stage1, stage2 = lines.split("Output directory: /patents/results/publications", 1)
    validate = job_metrics(stage1, "publications")
    trends = job_metrics(stage2, "ipc_counts")
    c1, c2 = validate["counters"], trends["counters"]
    assert c1["Map input records"] == manifest["input_rows"] == parity["input_rows"]
    assert c1["Reduce output records"] == c2["Map input records"] == parity["verified_publications"]
    assert parity["exact_parity"] and c2["Reduce output records"] == parity["output_keys"]
    assert c2["Combine output records"] == c2["Reduce input records"]
    fsck = (args.lab / "hdfs-fsck.txt").read_text()
    if "is HEALTHY" not in fsck:
        raise ValueError("HDFS block health check did not pass")
    blocks = len(re.findall(r"Live_repl=1", fsck))
    if blocks != manifest["input_parts"]:
        raise ValueError("HDFS input block inventory differs from staged partitions")
    yarn = args.lab / "yarn-nodes.txt"
    if yarn.exists() and not re.search(r"Total Nodes:\s*1\b.*?\bRUNNING\b", yarn.read_text(), re.S):
        raise ValueError("Expected one running YARN NodeManager")
    mode = "yarn" if yarn.exists() else "local"
    counts = read_outputs(args.lab / "export/ipc_counts")
    assert len(counts) == parity["output_keys"]
    report = dict(
        hadoop="3.5.0", runtime_mode=mode, hdfs_datanodes=1, hdfs_input_blocks=blocks,
        hdfs_replication=1, hdfs_input_health="HEALTHY", **timing,
        raw_rows_per_second=manifest["input_rows"] / timing["two_job_elapsed_seconds"],
        data_quality_and_parity=parity, validation_job=validate, trends_job=trends,
        combiner_record_reduction=1 - c2["Combine output records"] / c2["Combine input records"],
    )
    args.results.mkdir(exist_ok=True)
    (args.results / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.results / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.results / "ipc_section_year.tsv").open("w", encoding="utf-8") as stream:
        print("year", "ipc_section", "publications", sep="\t", file=stream)
        for key, count in sorted(counts.items()):
            year, kind, section = key.split("|")
            if kind == "section":
                print(year, section, count, sep="\t", file=stream)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
