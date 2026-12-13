"""Deterministic local embeddings for testing without model credentials."""

import hashlib
import math
import re

from src.libs.embedding.base_embedding import BaseEmbedding


class HashedEmbedding(BaseEmbedding):
    """Project word and character features into a normalized hash vector."""

    def __init__(self, settings):
        self.dimensions = settings.embedding.dimensions

    def embed(self, texts, trace=None, **kwargs):
        self.validate_texts(texts)
        return [self._encode(text) for text in texts]

    def get_dimension(self):
        return self.dimensions

    def _encode(self, text: str) -> list[float]:
        text = " ".join(text.casefold().split())
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text):
            self._add(vector, "word:" + word, 2.0)
        for size in (2, 3):
            for index in range(len(text) - size + 1):
                self._add(vector, text[index:index + size], 1.0)

        length = math.sqrt(sum(value * value for value in vector))
        if not length:
            self._add(vector, text, 1.0)
            return vector
        return [value / length for value in vector]

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        key = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        vector[(key >> 1) % self.dimensions] += weight if key & 1 else -weight
