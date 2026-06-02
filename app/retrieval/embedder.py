"""
Embedder — generates vector embeddings for table schemas using sentence-transformers.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.utils.config import settings
from app.utils.logger import logger


class SchemaEmbedder:
    """Encodes table schema descriptions into dense vectors."""

    def __init__(self):
        self.model: SentenceTransformer | None = None
        self._loaded = False

    def load(self):
        """Load the sentence-transformer model."""
        if self._loaded:
            return

        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}...")
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self._loaded = True
        logger.info("Embedding model loaded successfully.")

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into normalized embeddings.

        Args:
            texts: List of strings to encode.

        Returns:
            numpy array of shape (len(texts), embedding_dim), L2-normalized.
        """
        if not self._loaded:
            self.load()

        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,  # For cosine similarity via inner product
            batch_size=64,
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode([text])[0]


# Singleton
embedder = SchemaEmbedder()
