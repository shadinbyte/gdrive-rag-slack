from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.core.redis_client import get_redis_client
from app.modules.documents import get_last_sync_status, ingest
from app.modules.documents.drive_client import DriveClient
from app.modules.documents.sync import sync_changes
from app.modules.documents.sync_state import PAGE_TOKEN_KEY, RETRY_KEY

FOLDER_MIME = "application/vnd.google-apps.folder"


@pytest.fixture(autouse=True)
def _clean_sync_keys():
    r = get_redis_client()
    for key in r.scan_iter("drive:sync:*"):
        r.delete(key)
    yield
    for key in r.scan_iter("drive:sync:*"):
        r.delete(key)


def _change(file_id, parents=("folder-A",), modified=None, mime="application/pdf"):
    meta = {"id": file_id, "mimeType": mime, "parents": list(parents)}
    if modified:
        meta["modifiedTime"] = modified
    return {"fileId": file_id, "file": meta}


def _sync(changes, *, folders=("folder-A",), indexed_mtime=None, stored_token="page-1",
          load_error=None, list_error=None):
    """Run sync_changes() with the Drive API, the store and ingestion mocked out."""
    if stored_token:
        get_redis_client().set(PAGE_TOKEN_KEY, stored_token)
    api = MagicMock()
    if list_error:
        api.changes().list().execute.side_effect = list_error
    else:
        api.changes().list().execute.return_value = {"changes": changes, "newStartPageToken": "page-2"}
    client = DriveClient()
    store = MagicMock()
    store.indexed_modified_time.return_value = indexed_mtime
    with patch.object(client, "api", return_value=api), \
         patch.object(client, "list_folder_ids", return_value=set(folders)) as list_folders, \
         patch.object(client, "get_start_page_token", return_value="bootstrap-token") as bootstrap, \
         patch.object(ingest, "load_documents", return_value=["doc"], side_effect=load_error) as load, \
         patch.object(ingest, "chunk_documents", return_value=["node"]):
        summary = sync_changes(client, store)
    return SimpleNamespace(summary=summary, store=store, load=load, list_folders=list_folders, bootstrap=bootstrap)


def _retry_set() -> set[str]:
    return set(get_redis_client().smembers(RETRY_KEY))


def test_reindexes_in_scope_file_and_removes_out_of_scope_file():
    res = _sync([_change("inside"), _change("moved-out", parents=("other-folder",))])

    assert res.summary["files_updated"] == ["inside"]
    assert res.summary["files_removed"] == ["moved-out"]
    res.store.replace_file.assert_called_once_with("inside", ["node"])
    res.store.delete_file.assert_called_once_with("moved-out")
    assert get_redis_client().get(PAGE_TOKEN_KEY) == "page-2"


def test_removed_file_without_parents_is_deleted():
    res = _sync([{"fileId": "deleted", "removed": True}])

    assert res.summary["files_removed"] == ["deleted"]
    res.store.delete_file.assert_called_once_with("deleted")
    res.load.assert_not_called()


def test_folder_change_refreshes_folder_cache():
    res = _sync([_change("renamed-folder", mime=FOLDER_MIME)])

    assert res.summary["changed_count"] == 0
    assert res.list_folders.call_args_list[-1].kwargs.get("use_cache") is False


def test_bootstraps_page_token_when_none_stored():
    res = _sync([], folders=(), stored_token=None)
    res.bootstrap.assert_called_once()


def test_unchanged_modified_time_skips_reindex():
    """Permission or sharing changes do not bump modifiedTime and must not re-embed."""
    same = "2026-08-01T00:00:00.000Z"
    res = _sync([_change("unchanged", modified=same)], indexed_mtime=same)

    assert res.summary["skipped_unchanged"] == ["unchanged"]
    res.load.assert_not_called()


def test_changed_modified_time_reindexes():
    res = _sync([_change("edited", modified="2026-08-15T00:00:00.000Z")], indexed_mtime="2026-08-01T00:00:00.000Z")

    assert res.summary["files_updated"] == ["edited"]
    res.store.replace_file.assert_called_once()


def test_failed_reindex_is_queued_for_retry_and_cursor_still_advances():
    """Regression: the cursor moved past a failed file, so it was never retried until edited again."""
    res = _sync([_change("broken")], load_error=RuntimeError("export failed"))

    assert res.summary["retry_pending"] == ["broken"]
    assert res.summary["files_updated"] == []
    assert _retry_set() == {"broken"}
    assert get_redis_client().get(PAGE_TOKEN_KEY) == "page-2"
    assert get_last_sync_status()["status"] == "partial"


def test_retry_runs_even_when_modified_time_is_unchanged():
    get_redis_client().sadd(RETRY_KEY, "broken")
    same = "2026-08-01T00:00:00.000Z"

    res = _sync([_change("broken", modified=same)], indexed_mtime=same)

    res.store.replace_file.assert_called_once()
    assert _retry_set() == set()


def test_retry_is_dropped_when_file_is_deleted():
    get_redis_client().sadd(RETRY_KEY, "broken")

    res = _sync([{"fileId": "broken", "removed": True}])

    res.load.assert_not_called()
    res.store.delete_file.assert_called_once_with("broken")
    assert _retry_set() == set()


def test_changes_list_failure_keeps_cursor():
    with pytest.raises(RuntimeError):
        _sync([], list_error=RuntimeError("Drive 503"))

    assert get_redis_client().get(PAGE_TOKEN_KEY) == "page-1"
    assert get_last_sync_status()["status"] == "error"


def test_last_sync_status_defaults_to_never_run():
    assert get_last_sync_status() == {"status": "never_run"}
