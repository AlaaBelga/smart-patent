"""Recalculate historical scores from committed evidence without training models."""
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

RESULTS = Path(__file__).resolve().parents[1] / "experiments/patent_transformer/results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


class SavedMetricTests(unittest.TestCase):
    def check_scores(self, truth, pred, labels, score):
        self.assertAlmostEqual(accuracy_score(truth, pred), score["accuracy"])
        self.assertAlmostEqual(f1_score(truth, pred, average="macro", labels=labels, zero_division=0),
                               score["macro_f1"])

    def test_section_confusion_matrices(self):
        original = read("local-final")
        matrices = [(original["test_confusion_matrix"], original["test"])]
        for comparison in ("comparison", "local-comparison"):
            matrices.extend((entry["confusion"], entry) for entry in read(comparison)["test"].values())
        for matrix, scores in matrices:
            actual, predicted = np.indices((8, 8))
            counts = np.ravel(matrix)
            self.check_scores(np.repeat(actual.ravel(), counts), np.repeat(predicted.ravel(), counts),
                              list(range(8)), scores)

    def test_automotive_routing_predictions(self):
        for name in ("automotive8", "next8"):
            artifact = read(name)
            truth = [r[-1] for r in artifact["manifest"]["test"]]
            scores = artifact["test"]
            if name == "automotive8":
                scores = scores[artifact["selection"]]
                pred, matrix = scores["predictions"], scores["confusion"]
            else:
                pred, matrix = artifact["predictions"], artifact["confusion"]
            self.check_scores(truth, pred, artifact["labels"], scores)
            np.testing.assert_array_equal(confusion_matrix(truth, pred, labels=artifact["labels"]), matrix)

    def test_expanded_routing_split_ids(self):
        manifest = read("next8")["manifest"]
        for column in (0, 1):  # publication number and family ID
            train, dev, test = [{r[column] for r in manifest[s]} for s in ("train", "dev", "test")]
            self.assertFalse((train & dev) | (train & test) | (dev & test))
