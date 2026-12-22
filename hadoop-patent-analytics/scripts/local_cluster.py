"""Configure loopback control endpoints for a single-machine HDFS and optional YARN lab."""
import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET


def xml(path, values):
    root = ET.Element("configuration")
    for name, value in values.items():
        prop = ET.SubElement(root, "property")
        ET.SubElement(prop, "name").text = name
        ET.SubElement(prop, "value").text = str(value)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def configure(state, scheduler):
    conf = state / "conf"
    conf.mkdir(parents=True)
    for subdirectory in ("logs", "pids", "tmp"):
        (state / subdirectory).mkdir()
    xml(conf / "core-site.xml", {
        "fs.defaultFS": "hdfs://127.0.0.1:19000",
        "hadoop.tmp.dir": state / "tmp",
    })
    xml(conf / "hdfs-site.xml", {
        "dfs.replication": 1,
        "dfs.namenode.name.dir": (state / "name").as_uri(),
        "dfs.datanode.data.dir": (state / "data").as_uri(),
        "dfs.namenode.http-address": "127.0.0.1:19870",
        "dfs.datanode.address": "127.0.0.1:19866",
        "dfs.datanode.http.address": "127.0.0.1:19864",
        "dfs.datanode.ipc.address": "127.0.0.1:19867",
        "dfs.datanode.hostname": "localhost",
        "dfs.namenode.datanode.registration.ip-hostname-check": "false",
    })
    mapred_home = Path(os.environ["HADOOP_HOME"]).resolve()
    mapred_env = f"HADOOP_MAPRED_HOME={mapred_home}"
    xml(conf / "mapred-site.xml", {
        "mapreduce.framework.name": scheduler,
        "yarn.app.mapreduce.am.env": mapred_env,
        "mapreduce.map.env": mapred_env,
        "mapreduce.reduce.env": mapred_env,
        "mapreduce.map.memory.mb": 512,
        "mapreduce.reduce.memory.mb": 512,
        "mapreduce.map.java.opts": "-Xmx384m",
        "mapreduce.reduce.java.opts": "-Xmx384m",
        "yarn.app.mapreduce.am.resource.mb": 512,
        "yarn.app.mapreduce.am.command-opts": "-Xmx384m",
        "mapreduce.local.map.tasks.maximum": 4,
        "mapreduce.local.reduce.tasks.maximum": 2,
    })
    xml(conf / "yarn-site.xml", {
        "yarn.resourcemanager.address": "127.0.0.1:18032",
        "yarn.resourcemanager.scheduler.address": "127.0.0.1:18030",
        "yarn.resourcemanager.resource-tracker.address": "127.0.0.1:18031",
        "yarn.resourcemanager.admin.address": "127.0.0.1:18033",
        "yarn.resourcemanager.webapp.address": "127.0.0.1:18088",
        "yarn.nodemanager.address": "127.0.0.1:18041",
        "yarn.nodemanager.localizer.address": "127.0.0.1:18040",
        "yarn.nodemanager.webapp.address": "127.0.0.1:18042",
        "yarn.nodemanager.local-dirs": state / "yarn-local",
        "yarn.nodemanager.log-dirs": state / "yarn-logs",
        "yarn.nodemanager.aux-services": "mapreduce_shuffle",
        "mapreduce.shuffle.port": 18080,
        "yarn.nodemanager.resource.memory-mb": 4096,
        "yarn.nodemanager.resource.cpu-vcores": 4,
        "yarn.scheduler.minimum-allocation-mb": 512,
        "yarn.scheduler.maximum-allocation-mb": 4096,
        "yarn.nodemanager.disk-health-checker.max-disk-utilization-per-disk-percentage": 99.0,
        "yarn.nodemanager.disk-health-checker.min-free-space-per-disk-mb": 1024,
        "yarn.nodemanager.pmem-check-enabled": "false",
        "yarn.nodemanager.vmem-check-enabled": "false",
    })
    xml(conf / "capacity-scheduler.xml", {
        "yarn.scheduler.capacity.root.queues": "default",
        "yarn.scheduler.capacity.root.default.capacity": 100,
    })
    print(conf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("--scheduler", choices=("yarn", "local"), default="yarn")
    args = parser.parse_args()
    configure(args.state.resolve(), args.scheduler)
