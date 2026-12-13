"""Validated options for a single workflow run."""

from __future__ import annotations

from dataclasses import replace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.core.settings import IngestionSettings, Settings

TopK = Annotated[int, Field(ge=1, le=100)]
CollectionName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,61}[a-zA-Z0-9]$")]
Enhancement = Literal["off", "rules", "llm", "llm_batch"]
ModelName = Annotated[str, Field(max_length=200)]


class WorkflowOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class IngestionOptions(WorkflowOptions):
    duplicate_policy: Literal["skip", "replace"] = "skip"
    extract_images: bool = False
    caption_images: bool = False
    splitter: Literal["recursive", "fixed_length", "semantic"] = "recursive"
    chunk_size: int = Field(default=200, ge=8, le=4000)
    chunk_overlap: int = Field(default=20, ge=0)
    similarity_threshold: float = Field(default=0.45, ge=0, le=1)
    refinement: Enhancement = "rules"
    metadata_enrichment: Enhancement = "rules"
    embedding: Literal["local_hash", "configured"] = "local_hash"
    embedding_model: ModelName = ""
    dimensions: int = Field(default=512, ge=64, le=8192)
    batch_size: int = Field(default=10, ge=1, le=100)
    build_keywords: bool = True

    @model_validator(mode="after")
    def validate_options(self) -> IngestionOptions:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("重叠长度必须小于片段长度")
        if self.caption_images and not self.extract_images:
            raise ValueError("生成图片描述需要启用图片提取")
        return self

    def apply(self, settings: Settings) -> Settings:
        ingestion = settings.ingestion or IngestionSettings(200, 20, "recursive", 10)
        embedding = replace(settings.embedding, dimensions=self.dimensions)
        if self.embedding == "local_hash":
            embedding = replace(embedding, provider="local_hash", model="word-char-hash-v1")
        elif self.embedding_model:
            embedding = replace(embedding, model=self.embedding_model)
        vision = settings.vision_llm
        if self.caption_images and not vision:
            raise ValueError("请先配置视觉模型，再开启图片描述。")
        return replace(
            settings,
            embedding=embedding,
            vision_llm=replace(vision, enabled=self.caption_images) if vision else None,
            ingestion=replace(
                ingestion,
                splitter=self.splitter,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                similarity_threshold=self.similarity_threshold,
                batch_size=self.batch_size,
                chunk_refiner=replace(
                    ingestion.chunk_refiner, use_llm=self.refinement.startswith("llm"),
                    batch_mode=self.refinement == "llm_batch",
                ),
                metadata_enricher=replace(
                    ingestion.metadata_enricher, use_llm=self.metadata_enrichment.startswith("llm"),
                    batch_mode=self.metadata_enrichment == "llm_batch",
                ),
            ),
        )


class QueryOptions(WorkflowOptions):
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    remove_stopwords: bool = True
    max_keywords: int = Field(default=20, ge=1, le=100)
    dense_top_k: TopK = 12
    sparse_top_k: TopK = 12
    bm25_k1: float = Field(default=1.5, gt=0, le=5)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    parallel_retrieval: bool = True
    fusion_method: Literal["rrf", "interleave"] = "rrf"
    fusion_top_k: TopK = 8
    rrf_k: int = Field(default=60, ge=1, le=200)
    reranker: Literal["none", "lexical", "llm", "cross_encoder"] = "none"
    rerank_top_k: TopK = 5
    rerank_model: ModelName = ""
    output: Literal["citations", "answer"] = "citations"
    output_top_k: TopK = 5
    answer_model: ModelName = ""
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=800, ge=64, le=8192)


class QueryRunRequest(WorkflowOptions):
    query: str = Field(min_length=1, max_length=4000)
    collection: CollectionName
    options: QueryOptions = Field(default_factory=QueryOptions)
