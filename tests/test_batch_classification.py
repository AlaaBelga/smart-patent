import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sklearn.metrics.pairwise import cosine_similarity

from src.classification.api import create_app
from src.classification.batch import classify, InputError, MAX_BODY, MAX_RECORDS, process_file
from src.classification.local_index import LocalIndex, _rank_groups


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        csv = Path(cls.temp.name) / "definitions.csv"
        csv.write_text("class_code,definition\nH01M 10/42,battery electrode\n"
                       "H01M 10/48,battery cathode\nB60L 53/10,electric vehicle charging\n"
                       "F01N 3/20,exhaust gas treatment\nA01B,spade\nA01C,spade\n")
        cls.index = LocalIndex(csv)
        cls.client = create_app(cls.index).test_client()

    def test_batch_matches_original_dense_ranking(self):
        # Independent oracle for the old row order, roll-up and score threshold.
        texts = ["battery charging", "vehicle exhaust", "spade", "zzzz"]
        groups = ["H01M 10/00", "H01M 10/00", "B60L 53/00", "F01N 3/00", "A01B", "A01C"]
        lengths = [9, 9, 9, 8, 4, 4]
        expected = []
        for scores in cosine_similarity(self.index.vectorizer.transform(texts), self.index.matrix):
            totals = {}
            for group, depth, score in zip(groups, lengths, scores):
                weighted = score * (1 + 0.5 * depth / max(lengths))
                if weighted > 0.01:
                    totals[group] = totals.get(group, 0) + weighted
            expected.append(sorted(totals, key=totals.get, reverse=True)[:4])
        self.assertEqual(self.index.search(texts), expected)
        self.assertEqual(expected[-2:], [["A01B", "A01C"], []])

    def test_parent_title_adds_main_group_context(self):
        csv = Path(self.temp.name) / "definitions.csv"
        self.assertEqual(self.index.search(["electrochemical storage"]), [[]])
        enriched = LocalIndex(csv, parent_titles={"H01M 10/00": "electrochemical storage"})
        self.assertEqual(enriched.search(["electrochemical storage"]), [["H01M 10/00"]])

    def test_strongest_match_aggregations(self):
        matches = (
            [("many", 0.25)] * 6
            + [("strongest", 0.9), ("three", 0.45), ("three", 0.4), ("three", 0.35)]
        )
        self.assertEqual(_rank_groups(matches, "sum"), ["many", "three", "strongest"])
        self.assertEqual(_rank_groups(matches, "max"), ["strongest", "three", "many"])
        self.assertEqual(_rank_groups(matches, "top3"), ["three", "strongest", "many"])
        texts = ["spade", "battery", "zzzz"]
        shared = self.index.compare_rankings(texts)
        for method in ("sum", "max", "top3"):
            self.assertEqual([r[method] for r in shared], self.index.search(texts, ranking=method))
        self.assertEqual(self.index.search(texts), self.index.search(texts, ranking="sum"))

    def test_api_order_repeat_ids_and_unknown_text(self):
        records = [{"id": "x", "text": "battery"}, {"id": "x", "text": "zzzz"}]
        res = self.client.post("/v1/classify", json={"records": records})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json["results"], [{"id": "x", "codes": ["H01M 10/00"]}, {"id": "x", "codes": []}])

    def test_invalid_payloads(self):
        valid = {"id": "x", "text": "battery"}
        for payload in ({}, [], {"records": []}, {"records": [valid] * (MAX_RECORDS + 1)},
                        {"records": [valid, {"id": "y"}]}, {"records": [dict(valid, text="   ")]},
                        {"records": [dict(valid, id=123)]}, {"records": [dict(valid, text="x" * 8193)]}):
            with self.subTest(payload_type=type(payload)):
                res = self.client.post("/v1/classify", json=payload)
                self.assertEqual(res.status_code, 400)
                self.assertIn("error", res.json)

    def test_request_limits(self):
        for body, media, status in [(b"{", "application/json", 400), (b"{}", "text/plain", 415),
                                    (b" " * (MAX_BODY + 1), "application/json", 413)]:
            res = self.client.post("/v1/classify", data=body, content_type=media)
            self.assertEqual(res.status_code, status)
            self.assertIn("error", res.json)

    def test_bundled_index_resolves_and_ranks(self):
        index = LocalIndex()
        self.assertIn("B60L 53/00", index.search(["battery charging"])[0])
        self.assertEqual(index.search(["qzzxvvv"]), [[]])

    def test_maximum_batch(self):
        records = [{"id": str(i), "text": "battery"} for i in range(MAX_RECORDS)]
        res = self.client.post("/v1/classify", json={"records": records})
        self.assertEqual(res.status_code, 200)
        self.assertEqual([r["id"] for r in res.json["results"]], [r["id"] for r in records])

    def test_file_parity_and_retry(self):
        with TemporaryDirectory() as folder:
            source, dest = Path(folder) / "inputs", Path(folder) / "outputs"
            records = [{"id": str(i), "text": "spade"} for i in range(3)]
            source.write_text("".join(json.dumps(r) + "\n" for r in records))
            for size in (1, 2):
                process_file(self.index, source, dest, size)
                self.assertEqual([json.loads(s) for s in dest.read_text().splitlines()], classify(self.index, records))

    def test_failed_batch_preserves_prior_output(self):
        with TemporaryDirectory() as folder:
            source, dest = Path(folder) / "inputs", Path(folder) / "outputs"
            dest.write_text("prior")
            good = b'{"id":"ok","text":"battery"}\n'
            for bad in (b"broken", b'{"id":"invalid"}', b"\xff", b" " * (MAX_BODY + 1)):
                source.write_bytes(good + bad)
                with self.assertRaisesRegex(InputError, "line 2"):
                    process_file(self.index, source, dest, 1)
                self.assertEqual(dest.read_text(), "prior")
                self.assertEqual(set(Path(folder).iterdir()), {source, dest})

    def test_empty_input_and_same_file(self):
        with TemporaryDirectory() as folder:
            source, dest = Path(folder) / "inputs", Path(folder) / "outputs"
            source.touch()
            process_file(self.index, source, dest)
            self.assertEqual(dest.read_bytes(), b"")
            with self.assertRaises(InputError):
                process_file(self.index, source, source)
