import json
import tempfile
import unittest
from io import BytesIO
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.server import app
from src.core.settings import DEFAULT_SETTINGS_PATH, load_settings
from src.core.trace import TraceCollector
from src.ingestion import pipeline
from src.ingestion.storage.bm25_indexer import BM25Indexer


DOCUMENT = ("# Station guide\n\nSafety inspections happen every Wednesday at nine. "
            "The inspector checks the network and the sensors.\n\n"
            "Backup jobs run daily at 2 AM. Visitors need an appointment.")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        base = load_settings()
        self.settings = replace(
            base, vector_store=replace(base.vector_store, persist_directory=str(self.root / "chroma"))
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("src.api.workflows.load_settings", return_value=self.settings))
        stack.enter_context(patch("src.api.workflows.resolve_path", side_effect=self._path))
        stack.enter_context(patch.object(pipeline, "resolve_path", side_effect=self._path))
        stack.enter_context(patch(
            "src.api.workflows.TraceCollector",
            side_effect=lambda: TraceCollector(self._path("traces.jsonl")),
        ))
        self.client = stack.enter_context(TestClient(app))
        self.options = {
            "splitter": "fixed_length", "chunk_size": 36, "chunk_overlap": 3,
            "refinement": "off", "metadata_enrichment": "off", "dimensions": 128,
        }

    def _path(self, path):
        return self.root / path

    def upload(self, path, options, collection=None):
        data = {"options": json.dumps(options)}
        if collection is not None:
            data["collection"] = collection
        return self.client.post(
            f"/api/workflows/ingestion/{path}", data=data, files={"file": ("station.md", DOCUMENT)},
        )

    def ingest(self, collection, **options):
        response = self.upload("run", {**self.options, **options}, collection)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["success"], result["error"])
        return result

    def query(self, collection="lab-one", **options):
        response = self.client.post("/api/workflows/query/run", json={
            "query": "Wednesday inspections", "collection": collection, "options": options,
        })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["success"], result["error"])
        return result

    def test_preview_and_rebuild_use_requested_splitter_and_isolate_collections(self):
        old_settings = DEFAULT_SETTINGS_PATH.read_bytes()
        preview = self.upload("preview", self.options)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["chunks"][0]["text"], DOCUMENT[:36])
        self.assertFalse(self._path("data/db/ingestion_history.db").exists())

        first = self.ingest("lab-one")
        second = self.ingest("lab-two")
        self.assertEqual(first["doc_id"], second["doc_id"])
        self.assertNotEqual(first["trace"]["trace_id"], second["trace"]["trace_id"])
        self.assertEqual(first["chunk_count"], preview.json()["chunk_count"])
        self.assertTrue(self.ingest("lab-one")["skipped"])

        rebuilt = self.ingest("lab-one", duplicate_policy="replace", chunk_size=100, build_keywords=False)
        self.assertLess(rebuilt["chunk_count"], first["chunk_count"])
        self.assertEqual(len(self.query("lab-one", retrieval_mode="dense")["hits"]), rebuilt["chunk_count"])
        self.assertEqual(self.query("lab-one", retrieval_mode="sparse")["hits"], [])
        self.assertGreater(len(self.query("lab-two", retrieval_mode="sparse")["hits"]), 0)
        self.assertEqual(DEFAULT_SETTINGS_PATH.read_bytes(), old_settings)

    def test_retrieval_options_are_independent(self):
        self.ingest("lab-one", chunk_size=64)
        with ThreadPoolExecutor(max_workers=2) as workers:
            dense = workers.submit(self.query, retrieval_mode="dense", dense_top_k=3, fusion_top_k=2,
                                   output_top_k=2, reranker="lexical", rerank_top_k=1)
            sparse = workers.submit(self.query, retrieval_mode="sparse", sparse_top_k=1)
        dense_result, sparse_result = dense.result(), sparse.result()
        dense_stages = {stage["stage"]: stage["data"] for stage in dense_result["trace"]["stages"]}
        sparse_stages = {stage["stage"]: stage["data"] for stage in sparse_result["trace"]["stages"]}
        self.assertNotIn("sparse_retrieval", dense_stages)
        self.assertEqual(dense_stages["dense_retrieval"]["top_k"], 3)
        self.assertEqual(dense_stages["fusion"]["top_k"], 2)
        self.assertEqual(dense_stages["rerank"]["output_count"], 1)
        self.assertEqual(len(dense_result["hits"]), 1)
        self.assertNotIn("dense_retrieval", sparse_stages)
        self.assertEqual(sparse_stages["sparse_retrieval"]["top_k"], 1)
        self.assertEqual(len(sparse_result["hits"]), 1)
        traces = [json.loads(line) for line in self._path("traces.jsonl").read_text().splitlines()]
        self.assertEqual({trace["trace_id"] for trace in traces[-2:]}, {
            dense_result["trace"]["trace_id"], sparse_result["trace"]["trace_id"],
        })

    def test_answer_uses_selected_model_and_retrieved_context(self):
        from src.libs.llm.base_llm import ChatResponse

        self.ingest("lab-one", chunk_size=100)
        with patch("src.libs.llm.llm_factory.LLMFactory.create") as create:
            create.return_value.chat.return_value = ChatResponse("Wednesday at nine [1]", "test-model")
            result = self.query(
                retrieval_mode="sparse", output="answer", output_top_k=1,
                answer_model="test-model", temperature=0.3, max_tokens=448,
            )
            settings = create.call_args.args[0]
            messages = create.return_value.chat.call_args.args[0]
        self.assertEqual((settings.llm.model, settings.llm.temperature, settings.llm.max_tokens),
                         ("test-model", 0.3, 448))
        self.assertIn(result["hits"][0]["text"], messages[-1].content)
        self.assertEqual(result["text"], "Wednesday at nine [1]")

    def test_invalid_input_and_semantic_preview(self):
        invalid = self.upload("preview", {**self.options, "chunk_overlap": 36})
        self.assertEqual(invalid.status_code, 422)
        invalid_collection = self.upload("run", self.options, "a/b")
        self.assertEqual(invalid_collection.status_code, 422)
        semantic = self.upload("preview", {**self.options, "splitter": "semantic", "chunk_size": 65})
        self.assertEqual(semantic.status_code, 200, semantic.text)
        self.assertGreater(semantic.json()["chunk_count"], 1)
        self.assertTrue(all(chunk["length"] <= 65 for chunk in semantic.json()["chunks"]))

    def test_rebuild_restores_previous_index_if_keyword_write_fails(self):
        self.ingest("lab-one")
        dense_before = self.query(retrieval_mode="dense")["hits"]
        sparse_before = self.query(retrieval_mode="sparse")["hits"]
        with patch.object(BM25Indexer, "add_documents", side_effect=OSError("index write failed")):
            response = self.upload("run", {
                **self.options, "duplicate_policy": "replace", "chunk_size": 90,
            }, "lab-one")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["success"])
        self.assertEqual(self.query(retrieval_mode="dense")["hits"], dense_before)
        self.assertEqual(self.query(retrieval_mode="sparse")["hits"], sparse_before)
        self.assertTrue(self.ingest("lab-one")["skipped"])

    def test_preview_reads_pdf_and_docx(self):
        import pymupdf

        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Inspection Wednesday")
            pdf_bytes = pdf.tobytes()

        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("[Content_Types].xml", (
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Override PartName="/word/document.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                '</Types>'
            ))
            archive.writestr("word/document.xml", (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Inspection Wednesday</w:t></w:r></w:p></w:body></w:document>'
            ))

        for name, content in (("station.pdf", pdf_bytes), ("station.docx", buffer.getvalue())):
            with self.subTest(name=name):
                response = self.client.post(
                    "/api/workflows/ingestion/preview",
                    data={"options": json.dumps(self.options)},
                    files={"file": (name, content)},
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("Inspection Wednesday", response.json()["chunks"][0]["text"])
