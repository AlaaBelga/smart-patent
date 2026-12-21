"""Offline IPC definition retrieval shared by the UI, API and batch job."""
from collections import Counter
from heapq import heappush, heapreplace
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

RANKINGS = ("sum", "max", "top3")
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

    def search(self, texts, *, ranking="sum"):
        """Rank up to four codes, preserving input order and CSV tie order."""
        if ranking not in RANKINGS:
            raise ValueError(f"unknown ranking: {ranking}")
        return [result[ranking] for result in self._rank(texts, (ranking,))]

    def compare_rankings(self, texts):
        """Score all methods against the same sparse definition matches."""
        return self._rank(texts, RANKINGS)

    def _rank(self, texts, rankings):
        # Match sklearn cosine_similarity's second normalization. Its rounding
        # matters when different IPC groups tie at the edge of the top four.
        queries = normalize(self.vectorizer.transform(texts), copy=False)
        scores = (queries @ self.postings).tocsr()
        scores.sort_indices()  # legacy ranking resolves ties by first CSV occurrence
        output = []
        for start, stop in zip(scores.indptr[:-1], scores.indptr[1:]):
            indices = scores.indices[start:stop]
            weights = scores.data[start:stop] * self.depth_bonus[indices]
            matches = [(self.groups[i], w) for i, w in zip(indices, weights) if w > 0.01]
            output.append({method: _rank_groups(matches, method) for method in rankings})
        return output


def _rank_groups(matches, ranking):
    scores = Counter()
    if ranking == "top3":
        best = {}
        for group, score in matches:
            heap = best.setdefault(group, [])
            if len(heap) < 3:
                heappush(heap, score)
            elif score > heap[0]:
                heapreplace(heap, score)
        scores.update({group: sum(heap) for group, heap in best.items()})
    elif ranking == "max":
        for group, score in matches:
            scores[group] = max(scores[group], score)
    else:
        for group, score in matches:
            scores[group] += score
    return [group for group, _ in scores.most_common(4)]
