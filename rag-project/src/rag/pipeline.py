"""End-to-end RAG pipeline: ingest -> retrieve -> generate."""
from typing import Dict, List

from .chunker import chunk_text
from .embedder import Embedder
from .generator import Generator
from .loader import load_documents
from .vector_store import VectorStore


class RAGPipeline:
    def __init__(self, index_dir: str = "index"):
        self.index_dir = index_dir
        self.embedder = Embedder()

    def ingest(self, data_dir: str, chunk_size: int = 800, overlap: int = 150) -> int:
        docs = load_documents(data_dir)
        records: List[Dict[str, str]] = []
        for doc in docs:
            for chunk in chunk_text(doc["text"], chunk_size, overlap):
                records.append({"source": doc["source"], "text": chunk})
        if not records:
            raise RuntimeError(f"No readable documents found in '{data_dir}'.")
        vectors = self.embedder.embed([r["text"] for r in records])
        store = VectorStore()
        store.add(vectors, records)
        store.save(self.index_dir)
        return len(records)

    def retrieve(self, question: str, k: int = 4) -> List[Dict]:
        store = VectorStore.load(self.index_dir)
        query_vec = self.embedder.embed([question])[0]
        return store.search(query_vec, k)

    def ask(self, question: str, k: int = 4):
        contexts = self.retrieve(question, k)
        answer = Generator().answer(question, contexts)
        return answer, contexts
