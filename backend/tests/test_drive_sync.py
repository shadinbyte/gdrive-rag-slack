import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from llama_index.core import Document

from app.core.redis_client import get_redis_client
from app.modules.documents import ingest
from app.modules.documents.drive_client import DriveClient
from app.modules.documents.sync import sync_changes
from app.modules.documents.sync_state import PAGE_TOKEN_KEY, get_last_sync_status

FOLDER_MIME = "application/vnd.google-apps.folder"


@pytest.fixture(autouse=True)
def _clean_sync_keys():
    r = get_redis_client()
    for key in r.scan_iter("drive:sync:*"):
        r.delete(key)
    yield
    for key in r.scan_iter("drive:sync:*"):
        r.delete(key)


def _file_change(file_id, parents=("folder-A",), modified=None, mime="application/pdf"):
    meta = {"id": file_id, "mimeType": mime, "parents": list(parents)}
    if modified:
        meta["modifiedTime"] = modified
    return {"fileId": file_id, "file": meta}


def _sync(changes, *, folders=("folder-A",), indexed_mtime=None, stored_token="page-1"):
    """Run sync_changes() with the Drive API, store and ingestion mocked out."""
    if stored_token:
        get_redis_client().set(PAGE_TOKEN_KEY, stored_token)
    api = MagicMock()
    api.changes().list().execute.return_value = {"changes": changes, "newStartPageToken": "page-2"}
    client = DriveClient()
    store = MagicMock()
    store.delete_file.return_value = 0
    store.indexed_modified_time.return_value = indexed_mtime
    with patch.object(client, "api", return_value=api), \
         patch.object(client, "list_folder_ids", return_value=set(folders)) as list_folders, \
         patch.object(client, "get_start_page_token", return_value="bootstrap-token") as bootstrap, \
         patch.object(ingest, "load_documents", return_value=["doc"]) as load, \
         patch.object(ingest, "chunk_documents", return_value=["node"]) as chunk:
        summary = sync_changes(client, store)
    return SimpleNamespace(
        summary=summary, store=store, load=load, chunk=chunk, list_folders=list_folders, bootstrap=bootstrap
    )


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


def test_sync_reindexes_in_scope_file_and_ignores_out_of_scope():
    out = _file_change("out-of-scope-file", parents=("some-other-folder",))
    res = _sync([_file_change("in-scope-file"), out])

    assert res.summary["files_updated"] == ["in-scope-file"]
    assert res.summary["files_removed"] == ["out-of-scope-file"]
    res.load.assert_called_once()
    assert res.load.call_args.kwargs["file_ids"] == ["in-scope-file"]
    res.chunk.assert_called_once()
    res.store.add_nodes.assert_called_once()
    # in-scope (clear stale chunks) and out-of-scope (pure removal) both get a delete
    assert res.store.delete_file.call_count == 2
    assert get_redis_client().get(PAGE_TOKEN_KEY) == "page-2"


def test_sync_handles_removed_file_without_parents():
    res = _sync([{"fileId": "deleted-file", "removed": True}])

    assert res.summary["files_removed"] == ["deleted-file"]
    assert res.summary["files_updated"] == []
    res.store.delete_file.assert_called_once_with("deleted-file")
    res.load.assert_not_called()


def test_sync_invalidates_folder_cache_on_folder_change():
    res = _sync([_file_change("moved-folder", mime=FOLDER_MIME)])

    assert res.summary["changed_count"] == 0
    # once for the initial scope set, once more (use_cache=False) after the folder change
    assert res.list_folders.call_count == 2
    assert res.list_folders.call_args_list[1].kwargs.get("use_cache") is False


def test_sync_bootstraps_page_token_when_none_stored():
    res = _sync([], folders=(), stored_token=None)
    res.bootstrap.assert_called_once()


def test_get_last_sync_status_defaults_to_never_run():
    assert get_last_sync_status() == {"status": "never_run"}


def test_sync_skips_reindex_when_modified_time_unchanged():
    """A change whose modifiedTime matches the index (e.g. a permission change) must not re-embed."""
    same = "2026-08-01T00:00:00.000Z"
    res = _sync([_file_change("unchanged-file", modified=same)], indexed_mtime=same)

    assert res.summary["skipped_unchanged"] == ["unchanged-file"]
    assert res.summary["files_updated"] == []
    res.store.delete_file.assert_not_called()
    res.load.assert_not_called()


def test_sync_reindexes_when_modified_time_changed():
    res = _sync(
        [_file_change("changed-file", modified="2026-08-15T00:00:00.000Z")],
        indexed_mtime="2026-08-01T00:00:00.000Z",
    )

    assert res.summary["files_updated"] == ["changed-file"]
    assert res.summary["skipped_unchanged"] == []
    res.store.delete_file.assert_called_once_with("changed-file")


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
