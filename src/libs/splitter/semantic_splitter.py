"""Split at low-similarity sentence boundaries, within a character budget."""

import re
from math import sqrt

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.splitter.base_splitter import BaseSplitter


class SemanticSplitter(BaseSplitter):
    def __init__(self, settings):
        self.size = settings.ingestion.chunk_size
        self.overlap = settings.ingestion.chunk_overlap
        self.batch_size = settings.ingestion.batch_size
        self.threshold = settings.ingestion.similarity_threshold
        if not 0 <= self.threshold <= 1 or not 0 <= self.overlap < self.size or self.batch_size < 1:
            raise ValueError("Invalid semantic similarity, chunk size, overlap or batch size")
        self.embedding = EmbeddingFactory.create(settings)
        self.fallback = RecursiveCharacterTextSplitter(
            chunk_size=self.size, chunk_overlap=0, separators=[""], strip_whitespace=False
        )

    def split_text(self, text, trace=None, **kwargs):
        self.validate_text(text)
        sentences = [
            fragment
            for sentence in re.split(r"(?<=[。！？；])|(?<=[.!?;])(?=\s)|(?<=\n)(?=\n)", text)
            for fragment in self.fallback.split_text(sentence)
            if fragment.strip()
        ]
        if len(sentences) <= 1:
            return [sentences[0].strip()] if sentences else []

        vectors = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start:start + self.batch_size]
            encoded = self.embedding.embed(batch, trace=trace)
            if len(encoded) != len(batch):
                raise ValueError("The embedding provider returned an unexpected number of sentence vectors")
            vectors.extend(encoded)

        chunks = []
        current = sentences[0]
        for index, sentence in enumerate(sentences[1:], 1):
            if (
                len(current) + len(sentence) > self.size
                or _cosine(vectors[index - 1], vectors[index]) < self.threshold
            ):
                chunks.append(current.strip())
                overlap = min(self.overlap, self.size - len(sentence))
                current = current[-overlap:] if overlap else ""
            current += sentence
        chunks.append(current.strip())
        return chunks


def _cosine(first: list[float], second: list[float]) -> float:
    product = sum(a * b for a, b in zip(first, second))
    norm = sqrt(sum(a * a for a in first) * sum(b * b for b in second))
    return product / norm if norm else 0.0
