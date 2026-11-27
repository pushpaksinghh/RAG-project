"""A tiny on-disk vector store using NumPy (cosine similarity)."""
import json
from pathlib import Path
from typing import List, Dict

import numpy as np


class VectorStore:
    def __init__(self):
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.records: List[Dict[str, str]] = []

    def add(self, vectors: np.ndarray, records: List[Dict[str, str]]) -> None:
        if len(vectors) != len(records):
            raise ValueError("vectors and records must have the same length")
        if self.vectors.size == 0:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.records.extend(records)

    def search(self, query_vector: np.ndarray, k: int = 4) -> List[Dict]:
        if self.vectors.size == 0:
            return []
        scores = self.vectors @ query_vector  # vectors are normalised
        top = np.argsort(-scores)[:k]
        return [{**self.records[i], "score": float(scores[i])} for i in top]

    def save(self, folder: str) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "records.json").write_text(
            json.dumps(self.records, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: str) -> "VectorStore":
        path = Path(folder)
        if not (path / "vectors.npy").exists():
            raise FileNotFoundError(
                f"No index found in '{folder}'. Run `python main.py ingest` first."
            )
        store = cls()
        store.vectors = np.load(path / "vectors.npy")
        store.records = json.loads((path / "records.json").read_text(encoding="utf-8"))
        return store
