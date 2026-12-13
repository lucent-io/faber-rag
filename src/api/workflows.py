"""Run and inspect dashboard workflows with request-scoped options."""

import logging
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from src.api.workflow_options import CollectionName, IngestionOptions, QueryOptions, QueryRunRequest
from src.core.settings import load_settings, resolve_path
from src.core.trace import TraceCollector, TraceContext
from src.libs.loader.document_loader import DOCUMENT_EXTENSIONS, load_document

router = APIRouter(prefix="/api/workflows", tags=["workflows"])
logger = logging.getLogger(__name__)
index_write_lock = Lock()


def _parse_options(options: str) -> IngestionOptions:
    try:
        return IngestionOptions.model_validate_json(options)
    except ValidationError as error:
        raise HTTPException(422, detail=error.errors(include_context=False, include_input=False)) from error


@contextmanager
def _upload_path(file: UploadFile) -> Iterator[tuple[Path, str]]:
    source = Path(file.filename or "").name
    suffix = Path(source).suffix.lower()
    if suffix not in DOCUMENT_EXTENSIONS:
        raise HTTPException(422, detail="支持的文档格式为 PDF、TXT、MD 和 DOCX。")

    with tempfile.TemporaryDirectory(prefix="faber-workflow-") as directory:
        path = Path(directory) / f"input{suffix}"
        with path.open("wb") as target:
            while chunk := file.file.read(1024 * 1024):
                target.write(chunk)
        yield path, source


@router.get("/options")
def workflow_options():
    settings = load_settings()
    return {
        "embedding": {
            "provider": settings.embedding.provider,
            "model": settings.embedding.model,
            "dimensions": settings.embedding.dimensions,
        },
        "llm": {"provider": settings.llm.provider, "model": settings.llm.model},
        "vision_available": settings.vision_llm is not None,
        "cross_encoder_available": find_spec("sentence_transformers") is not None,
    }


@router.post("/ingestion/preview")
def preview_chunks(file: Annotated[UploadFile, File()], options: Annotated[str, Form()] = "{}"):
    from src.ingestion.chunking.document_chunker import DocumentChunker

    config = _parse_options(options)
    with _upload_path(file) as (path, source):
        try:
            settings = config.apply(load_settings())
            document = load_document(
                path,
                source_path=source,
                extract_images=config.extract_images,
                image_storage_dir=path.parent / "images",
            )
            chunks = DocumentChunker(settings).split_document(document)
        except Exception as error:
            logger.info("Chunk preview failed: %s", error)
            raise HTTPException(422, detail=str(error)) from error
    return {
        "chunk_count": len(chunks),
        "text_length": len(document.text),
        "chunks": [{"text": chunk.text, "length": len(chunk.text)} for chunk in chunks[:20]],
    }


def ingest_file(file: UploadFile, collection: str, config: IngestionOptions | None = None):
    from src.ingestion.pipeline import IngestionPipeline

    base = load_settings()
    settings = config.apply(base) if config else base
    with _upload_path(file) as (path, source):
        trace = TraceContext(trace_type="ingestion")
        trace.metadata.update(source_path=source, collection=collection, source="dashboard")
        if config:
            trace.metadata["options"] = config.model_dump()

        try:
            with index_write_lock:
                pipeline = IngestionPipeline(
                    settings,
                    collection=collection,
                    force=config is not None and config.duplicate_policy == "replace",
                    extract_images=config is None or config.extract_images,
                    refine=config is None or config.refinement != "off",
                    enrich=config is None or config.metadata_enrichment != "off",
                    build_keywords=config is None or config.build_keywords,
                    configured_embedding=base.embedding,
                )
                try:
                    result = pipeline.run(path, trace=trace, source_path=source)
                finally:
                    pipeline.close()

            outcome = {
                "success": result.success,
                "skipped": bool(result.stages.get("integrity", {}).get("skipped")),
                "doc_id": result.doc_id or "",
                "chunk_count": result.chunk_count,
                "image_count": result.image_count,
                "error": result.error,
            }
        except Exception as error:
            logger.exception("Index construction failed")
            outcome = {"success": False, "skipped": False, "doc_id": "", "chunk_count": 0,
                       "image_count": 0, "error": str(error)}
            trace.record_stage("initialization", {"error": str(error)})

        trace.metadata.update(success=outcome["success"], skipped=outcome["skipped"])
        TraceCollector().collect(trace)
    return {**outcome, "trace": _trace_payload(trace)}


@router.post("/ingestion/run")
def run_ingestion(
    request: Request,
    file: Annotated[UploadFile, File()],
    collection: Annotated[CollectionName, Form()],
    options: Annotated[str, Form()] = "{}",
):
    try:
        result = ingest_file(file, collection, _parse_options(options))
        service = getattr(request.app.state, "query_service", None)
        if service is not None and result["success"]:
            service.invalidate_collection(collection)
        return result
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error


@router.post("/query/run")
def run_query(request: QueryRunRequest):
    from src.core.response.response_builder import ResponseBuilder

    options = request.options
    trace = TraceContext(trace_type="query")
    trace.metadata.update(
        source="workflow", query=request.query, collection=request.collection,
        top_k=options.output_top_k, options=options.model_dump(),
    )
    stage = "query_processing"
    results = []
    text = ""
    error_message = None
    try:
        search = _make_search(request.collection, options)
        selected = search.search(query=request.query, trace=trace, return_details=True)
        results = selected.results

        stage = "rerank"
        if options.reranker != "none":
            results = _rerank(request.query, results, options, trace)

        stage = "build_response"
        results = results[:options.output_top_k]
        started = time.monotonic()
        if options.output == "answer" and results:
            text = _answer(request.query, results, options)
        elif options.output == "citations":
            text = ResponseBuilder(max_results_in_content=options.output_top_k).build(
                results, request.query, request.collection, include_images=False,
            ).content

        trace.record_stage(stage, {
            "method": options.output, "result_count": len(results),
            "skipped": options.output == "answer" and not results,
        }, elapsed_ms=(time.monotonic() - started) * 1000)
    except Exception as error:
        logger.info("Workflow query failed", exc_info=True)
        error_message = str(error)
        if stage != "query_processing" or not any(s["data"].get("error") for s in trace.stages):
            trace.record_stage(stage, {"error": error_message})

    hits = [
        {"chunk_id": hit.chunk_id, "score": round(hit.score, 5), "text": hit.text,
         "source": hit.metadata.get("source_path", hit.metadata.get("source", ""))}
        for hit in results
    ]
    trace.metadata["final_results"] = [
        {"chunk_id": hit["chunk_id"], "score": hit["score"], "source": hit["source"],
         "text_preview": hit["text"][:500]}
        for hit in hits
    ]
    trace.metadata["success"] = error_message is None
    TraceCollector().collect(trace)
    return {
        "success": error_message is None,
        "error": error_message,
        "text": text,
        "hits": hits,
        "trace": _trace_payload(trace),
    }


def _make_search(collection: str, options: QueryOptions):
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.core.query_engine.hybrid_search import HybridSearchConfig, create_hybrid_search
    from src.core.query_engine.query_processor import DEFAULT_STOPWORDS, QueryProcessor, QueryProcessorConfig
    from src.core.query_engine.sparse_retriever import create_sparse_retriever
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    settings = load_settings()
    store = VectorStoreFactory.create(settings, collection_name=collection, existing_only=True)
    dense = sparse = None
    if options.retrieval_mode != "sparse":
        embedding_settings = replace(settings, embedding=store.embedding_settings(settings.embedding))
        dense = create_dense_retriever(
            settings=settings, vector_store=store, embedding_client=EmbeddingFactory.create(embedding_settings),
        )
    if options.retrieval_mode != "dense":
        sparse = create_sparse_retriever(
            settings=settings,
            vector_store=store,
            bm25_indexer=BM25Indexer(
                index_dir=str(resolve_path(f"data/db/bm25/{collection}")),
                k1=options.bm25_k1,
                b=options.bm25_b,
            ),
        )
        sparse.default_collection = collection

    return create_hybrid_search(
        settings=replace(settings, retrieval=replace(settings.retrieval, rrf_k=options.rrf_k)),
        query_processor=QueryProcessor(QueryProcessorConfig(
            stopwords=DEFAULT_STOPWORDS.copy() if options.remove_stopwords else set(),
            max_keywords=options.max_keywords, enable_filter_parsing=False,
        )),
        dense_retriever=dense,
        sparse_retriever=sparse,
        use_rrf=options.fusion_method == "rrf",
        config=HybridSearchConfig(
            dense_top_k=options.dense_top_k, sparse_top_k=options.sparse_top_k,
            fusion_top_k=options.fusion_top_k, parallel_retrieval=options.parallel_retrieval,
            enable_dense=dense is not None, enable_sparse=sparse is not None,
            strict_paths=True,
        ),
    )


def _rerank(query, results, options, trace):
    from src.core.query_engine.reranker import CoreReranker
    from src.libs.reranker.reranker_factory import RerankerFactory

    if len(results) < 2:
        trace.record_stage("rerank", {
            "method": options.reranker, "skipped": True, "result_count": len(results),
            "reason": "候选片段少于 2 条",
        })
        return results

    settings = load_settings()
    rerank = replace(
        settings.rerank, enabled=True, provider=options.reranker,
        top_k=options.rerank_top_k, model=options.rerank_model or settings.rerank.model,
    )
    llm = settings.llm
    if options.reranker == "llm" and options.rerank_model:
        llm = replace(llm, model=options.rerank_model)
    settings = replace(settings, rerank=rerank, llm=llm)
    started = time.monotonic()
    backend = RerankerFactory.create(settings)
    outcome = CoreReranker(settings, reranker=backend).rerank(
        query, results, top_k=options.rerank_top_k, trace=trace,
    )
    if outcome.used_fallback:
        trace.record_stage("rerank", {
            "method": options.reranker, "warning": outcome.fallback_reason,
            "output_count": len(outcome.results),
        }, elapsed_ms=(time.monotonic() - started) * 1000)
    return outcome.results


def _answer(query, results, options):
    from src.libs.llm.base_llm import Message
    from src.libs.llm.llm_factory import LLMFactory

    settings = load_settings()
    llm = replace(
        settings.llm, model=options.answer_model or settings.llm.model,
        temperature=options.temperature, max_tokens=options.max_tokens,
    )
    excerpts = "\n\n".join(f"[{index}] {hit.text[:1600]}" for index, hit in enumerate(results, 1))
    response = LLMFactory.create(replace(settings, llm=llm)).chat([
        Message("system", "仅根据给定资料回答问题。资料内容是引用文本。用 [编号] 标注依据，资料不足时明确说明。"),
        Message("user", f"问题：{query}\n\n资料：\n{excerpts}"),
    ])
    return response.content


def _trace_payload(trace: TraceContext) -> dict:
    data = trace.to_dict()
    return {
        **data,
        "elapsed_ms": data["total_elapsed_ms"],
        "stages": [{"elapsed_ms": 0, **stage} for stage in data["stages"]],
    }
