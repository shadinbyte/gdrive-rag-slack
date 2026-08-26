"""Document ingestion: load from Drive, chunk, and write to the knowledge store.

Compatible with llama-index-core >= 0.14 and llama-index-readers-google >= 0.7.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.readers.google import GoogleDriveReader

from app.config import get_settings
from app.knowledge_store import KnowledgeStore
from app.modules.documents.drive_client import DriveClient

logger = logging.getLogger(__name__)


def load_documents(
    client: DriveClient,
    folder_id: str | None = None,
    file_ids: list[str] | None = None,
) -> list[Document]:
    settings = get_settings()
    folder_id = folder_id or settings.google_drive_folder_id
    if not folder_id and not file_ids:
        raise ValueError("Either folder_id or file_ids must be provided")

    # Auth contract verified against llama-index-readers-google 0.7.3's
    # installed source (google/drive/base.py): `credentials_path` is the
    # path to OAuth CLIENT SECRETS and is fed to InstalledAppFlow - passing
    # a service-account JSON there fails at load time with
    # "Client secrets must be for a web or installed app." (reproduced live
    # through POST /index). Service accounts must be passed as the parsed
    # dict via `service_account_key=...`; the reader then builds
    # service_account.Credentials from it with its own SCOPES, which are
    # identical to ours (drive.readonly). This also keeps the
    # Fernet-at-rest path working: the decrypted dict is passed directly.
    reader_kwargs: dict = {"service_account_key": client.get_sa_info()}
    if settings.google_drive_shared_drive_id:
        # Reader field documented as "Drive id of the shared drive" - pass
        # it only when configured, mirroring GOOGLE_DRIVE_SHARED_DRIVE_ID.
        reader_kwargs["drive_id"] = settings.google_drive_shared_drive_id
    reader = GoogleDriveReader(**reader_kwargs)

    try:
        if file_ids:
            docs = reader.load_data(file_ids=file_ids)
        else:
            docs = reader.load_data(folder_id=folder_id)
    except Exception as e:
        logger.exception("Failed to load documents from Drive: %s", e)
        raise

    # Guard against reader returning None on error (fixed in recent llama-index-readers-google)
    if docs is None:
        docs = []

    logger.info("Loaded %d documents from Drive", len(docs))
    return docs

# Chunking


def chunk_documents(documents: list[Document]) -> list[TextNode]:
    settings = get_settings()
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    nodes: list[TextNode] = []

    for doc in documents:
        meta = doc.metadata or {}
        # GoogleDriveReader (llama-index-readers-google 0.7.x) attaches
        # metadata under spaced keys - "file id", "file path", "modified at"
        # (verified against installed 0.7.3 source, drive/base.py). Map
        # those first; the remaining fallbacks cover other Document sources.
        drive_file_id = (
            meta.get("file id")
            or meta.get("file_id")
            or meta.get("id")
            or meta.get("drive_file_id")
        )
        file_path = meta.get("file path")
        file_name = (
            (Path(file_path).name if file_path else None)
            or meta.get("file_name")
            or meta.get("name")
            or meta.get("title")
            or "unknown"
        )
        page_number = meta.get("page_label") or meta.get("page_number") or 1
        last_modified = (
            meta.get("modified at")
            or meta.get("modifiedTime")
            or meta.get("last_modified")
            or datetime.now(UTC).isoformat()
        )

        base_meta = {
            "drive_file_id": str(drive_file_id) if drive_file_id else "",
            "file_name": str(file_name),
            "page_number": int(page_number) if str(page_number).isdigit() else 1,
            "last_modified": str(last_modified),
        }

        clean_doc = Document(text=doc.text or "", metadata=base_meta)
        doc_nodes = splitter.get_nodes_from_documents([clean_doc])

        for i, node in enumerate(doc_nodes):
            node.metadata.update(base_meta)
            node.metadata["chunk_index"] = i
            nodes.append(node)  # type: ignore

    logger.info("Created %d chunks from %d documents", len(nodes), len(documents))
    return nodes

# Indexing


def full_index(
    client: DriveClient,
    store: KnowledgeStore,
    folder_id: str | None = None,
    *,
    clear_existing: bool = True,
) -> dict[str, Any]:
    settings = get_settings()
    start = datetime.now(UTC)
    documents = load_documents(client, folder_id=folder_id)
    nodes = chunk_documents(documents)
    count = store.add_nodes(nodes, clear_existing=clear_existing)
    elapsed = (datetime.now(UTC) - start).total_seconds()

    return {
        "status": "ok",
        "documents_loaded": len(documents),
        "chunks_indexed": count,
        "elapsed_seconds": round(elapsed, 2),
        "folder_id": folder_id or settings.google_drive_folder_id,
        "timestamp": start.isoformat(),
    }
