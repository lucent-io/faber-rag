"""Local reranking by the fraction of query terms covered by each chunk."""

from src.core.query_engine.query_processor import QueryProcessor, QueryProcessorConfig
from src.libs.reranker.base_reranker import BaseReranker


class LexicalReranker(BaseReranker):
    def __init__(self, settings, **kwargs):
        self.processor = QueryProcessor(QueryProcessorConfig(enable_filter_parsing=False))

    def rerank(self, query, candidates, trace=None, **kwargs):
        terms = {term.casefold() for term in self.processor.process(query).keywords}
        if not terms:
            return candidates

        scored = []
        for candidate in candidates:
            text = candidate["text"].casefold()
            coverage = sum(term in text for term in terms) / len(terms)
            scored.append({**candidate, "rerank_score": coverage})
        return sorted(scored, key=lambda item: item["rerank_score"], reverse=True)
