"""Offline IPC definition retrieval shared by the UI, API and batch job."""
from collections import Counter
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFINITIONS = Path(__file__).resolve().parents[2] / "classes" / "ipc_definitions.csv"


def roll_up_to_main_group(code):
    match = re.match(r"^([A-H]\d{2}[A-Z])(\d+)/", re.sub(r"\s+", "", code))
    return f"{match[1]} {match[2]}/00" if match else code


class LocalIndex:
    def __init__(self, path=DEFINITIONS):
        self.frame = pd.read_csv(path)
        self.frame["definition_clean"] = self.frame["definition"].fillna("").astype(str).str.lower()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.frame["definition_clean"])
        self.postings = normalize(self.matrix).T.tocsr()
        codes = self.frame["class_code"]
        lengths = codes.str.replace(" ", "").str.len().to_numpy()
        self.depth_bonus = 1.0 + lengths / lengths.max() * 0.5
        self.groups = codes.map(roll_up_to_main_group).tolist()

    def search(self, texts):
        """Rank up to four codes per English input, preserving input and tie order."""
        # Match sklearn cosine_similarity's second normalization. Its rounding
        # matters when different IPC groups tie at the edge of the top four.
        queries = normalize(self.vectorizer.transform(texts), copy=False)
        scores = (queries @ self.postings).tocsr()
        scores.sort_indices()  # legacy ranking resolves ties by first CSV occurrence
        output = []
        for start, stop in zip(scores.indptr[:-1], scores.indptr[1:]):
            totals = Counter()
            indices = scores.indices[start:stop]
            weights = scores.data[start:stop] * self.depth_bonus[indices]
            for index, weight in zip(indices, weights):
                if weight > 0.01:
                    totals[self.groups[index]] += weight
            output.append([group for group, _ in totals.most_common(4)])
        return output
