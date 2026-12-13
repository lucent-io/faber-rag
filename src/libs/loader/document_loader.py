"""Select a document parser by file extension."""

import hashlib
from pathlib import Path

from src.core.types import Document
from src.libs.loader.pdf_loader import PdfLoader

DOCUMENT_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}


def load_document(
    file_path: str | Path,
    *,
    source_path: str,
    file_hash: str | None = None,
    extract_images: bool = False,
    image_storage_dir: str | Path = "data/images",
    image_namespace: str = "",
) -> Document:
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix not in DOCUMENT_EXTENSIONS:
        raise ValueError("支持的文档格式为 PDF、TXT、MD 和 DOCX。")

    if suffix == ".pdf":
        document = PdfLoader(
            extract_images=extract_images,
            image_storage_dir=image_storage_dir,
            image_namespace=image_namespace,
        ).load(path)
        document.metadata["source_path"] = source_path
        return document

    if suffix == ".docx":
        from markitdown import MarkItDown

        text = MarkItDown().convert(str(path)).text_content
    else:
        text = path.read_text(encoding="utf-8-sig")

    doc_hash = file_hash or hashlib.sha256(path.read_bytes()).hexdigest()
    return Document(
        id=f"doc_{doc_hash[:16]}",
        text=text,
        metadata={"source_path": source_path, "doc_type": suffix[1:], "doc_hash": doc_hash},
    )
