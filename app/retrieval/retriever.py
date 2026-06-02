"""
FAISS-based schema retriever.

Builds a vector index from table schema text and retrieves
the most relevant tables for a natural language question.
"""

import numpy as np
import faiss

from app.retrieval.schema_loader import schema_loader
from app.retrieval.embedder import embedder
from app.utils.config import settings
from app.utils.logger import logger


class SchemaRetriever:
    """Retrieves relevant database tables using FAISS cosine similarity search."""

    def __init__(self):
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []
        self._built = False

    def build_index(self):
        """Build the FAISS index from all loaded table schemas."""
        if self._built:
            return

        schema_loader.load()
        embedder.load()

        texts = [item["text"] for item in schema_loader.table_texts]
        self.metadata = schema_loader.table_texts.copy()

        logger.info(f"Building FAISS index for {len(texts)} tables...")

        embeddings = embedder.encode(texts)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self._built = True
        logger.info(f"FAISS index ready: {self.index.ntotal} vectors, dim={dim}")

    def retrieve(self, question: str, db: str | None = None, top_k: int | None = None) -> dict:
        """
        Retrieve the most relevant tables for a question.

        Returns dict with: retrieved_tables, scores, confidence, details
        """
        if not self._built:
            self.build_index()

        top_k = top_k or settings.TOP_K
        query_vec = embedder.encode_single(question).reshape(1, -1)

        # Search extra candidates when filtering by db
        search_k = min(top_k * 4, self.index.ntotal) if db else top_k
        scores, indices = self.index.search(query_vec, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if db and meta["db"] != db:
                continue

            results.append({
                "table_name": meta["table_name"],
                "db": meta["db"],
                "score": float(score),
                "schema_text": meta["text"],
            })
            if len(results) >= top_k:
                break

        table_names = [r["table_name"] for r in results]
        result_scores = [round(r["score"], 4) for r in results]
        confidence = round(float(np.mean(result_scores)) if result_scores else 0.0, 4)

        logger.info(f"Retrieved tables={table_names}, confidence={confidence}")

        return {
            "retrieved_tables": table_names,
            "scores": result_scores,
            "confidence": confidence,
            "details": results,
        }


retriever = SchemaRetriever()
