import importlib.util
from unittest.mock import patch

from llama_index.core import Document

from app.modules.documents import ingest
from app.modules.documents.drive_client import DriveClient


def test_load_documents_passes_service_account_key_not_client_secrets():
    """
    Regression: the service-account JSON used to be passed to GoogleDriveReader
    as `credentials_path` (OAuth client secrets), which failed every POST /index
    with "Client secrets must be for a web or installed app." It must go through
    `service_account_key=<parsed dict>`.
    """
    client = DriveClient()
    client._sa_info = {"type": "service_account", "client_email": "sa@test.iam"}
    with patch("app.modules.documents.ingest.GoogleDriveReader") as reader_cls:
        reader_cls.return_value.load_data.return_value = ["doc1", "doc2"]
        docs = ingest.load_documents(client, file_ids=["f1", "f2"])

    assert docs == ["doc1", "doc2"]
    kwargs = reader_cls.call_args.kwargs
    assert kwargs.get("service_account_key") == client._sa_info
    assert "credentials_path" not in kwargs
    reader_cls.return_value.load_data.assert_called_once_with(file_ids=["f1", "f2"])


def test_chunk_documents_maps_reader_metadata_keys():
    """
    Regression: GoogleDriveReader attaches metadata under spaced keys
    ("file id", "file path", "modified at"), which chunk_documents() once
    ignored - every citation showed file_name=unknown and an empty drive_file_id.
    """
    reader_meta = {
        "file id": "abc123",
        "file path": "Reports/Q3/report.pdf",
        "modified at": "2026-08-02T12:34:56.789Z",
    }
    legacy_meta = {"file_id": "legacy-id", "name": "legacy.txt", "modifiedTime": "2026-07-01T00:00:00.000Z"}

    nodes = ingest.chunk_documents(
        [Document(text="reader doc", metadata=reader_meta), Document(text="legacy doc", metadata=legacy_meta)]
    )

    reader_nodes = [n for n in nodes if n.metadata["drive_file_id"] == "abc123"]
    assert reader_nodes, "reader-style metadata must map to drive_file_id"
    assert all(n.metadata["file_name"] == "report.pdf" for n in reader_nodes)
    assert all(n.metadata["last_modified"] == "2026-08-02T12:34:56.789Z" for n in reader_nodes)


def test_file_parsers_are_installed():
    """
    Regression: without llama-index-readers-file, Drive PDFs/DOCX are indexed as
    raw bytes ("%PDF-1.4 1 0 obj ...") with only a log warning, so answers from
    those files are silently wrong.
    """
    assert importlib.util.find_spec("llama_index.readers.file") is not None
