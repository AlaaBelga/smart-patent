import json
from pathlib import Path
import subprocess
import sys
import unittest

WORKER = Path(__file__).resolve().parents[1] / "jobs/analytics.py"


class StreamingTests(unittest.TestCase):
    def run_worker(self, name, data):
        return subprocess.run([sys.executable, str(WORKER), name], input=data, text=True,
                              capture_output=True, check=True)

    def test_validation_deduplication_and_counts(self):
        records = [
            ["US-1-A", 20240102, ["A01B 1/02"]],
            ["US-1-A", 20240102, ["A01B1/04"]],
            ["US-2-A", 20240103, ["B01D1/02"]],
            ["US-2-A", 20240103, ["B01D3/02"]],
            ["US-3-A", 20240230, ["A01B1/02"]],
            ["US-4-A", 20240401, []],
            ["US-5-A", 20240501, ["B01D1/02", "B01D3/02"]],
            ["US-6-A", 20240501, ["B01D1/02", "B01D 1/02"]],
        ]
        raw = "".join(json.dumps(record) + "\n" for record in records) + "not-json\n"
        mapped = self.run_worker("validate", raw)
        for counter in ("MalformedRows,1", "InvalidPublicationDate,1",
                        "AmbiguousPrimaryIPC,1", "MissingPrimaryIPC,1"):
            self.assertIn(counter, mapped.stderr)
        deduped = self.run_worker("deduplicate", "".join(sorted(mapped.stdout.splitlines(keepends=True))))
        self.assertEqual(deduped.stdout, "US-1-A\t2024\tA01B1/00\nUS-6-A\t2024\tB01D1/00\n")
        self.assertIn("ExactDuplicateRows,1", deduped.stderr)
        self.assertIn("ConflictingRows,2", deduped.stderr)
        events = self.run_worker("aggregate", deduped.stdout)
        reduced = self.run_worker("sum", "".join(sorted(events.stdout.splitlines(keepends=True))))
        self.assertEqual(reduced.stdout.splitlines(), [
            "2024|group|A01B1/00\t1", "2024|group|B01D1/00\t1",
            "2024|section|A\t1", "2024|section|B\t1",
        ])

    def test_combiner_preserves_counts(self):
        a = self.run_worker("sum", "2024|section|A\t1\n2024|section|A\t1\n")
        b = self.run_worker("sum", "2024|section|A\t1\n2024|section|B\t1\n")
        merged = self.run_worker("sum", "".join(sorted((a.stdout + b.stdout).splitlines(keepends=True))))
        self.assertEqual(merged.stdout, "2024|section|A\t3\n2024|section|B\t1\n")


if __name__ == "__main__":
    unittest.main()
