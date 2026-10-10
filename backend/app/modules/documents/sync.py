"""Incremental Drive sync: apply everything that changed since the stored cursor.

Pulls changes.list() since the last stored pageToken and re-indexes only the
affected files. Deleting a file's chunks (or inserting new ones) goes through
the knowledge store, which keeps BM25 and the vector handle consistent, so
callers of sync_changes() never have to refresh anything afterwards.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings
from app.core.redis_client import get_redis_client
from app.knowledge_store import KnowledgeStore
from app.modules.documents import ingest
from app.modules.documents.drive_client import FOLDER_MIME_TYPE, DriveClient
from app.modules.documents.sync_state import PAGE_TOKEN_KEY, RETRY_KEY, record_last_sync

logger = logging.getLogger(__name__)


def sync_changes(client: DriveClient, store: KnowledgeStore) -> dict[str, Any]:
    """
    Pull everything that changed since the last stored pageToken and
    incrementally re-index just those files. Safe to call with no watch
    channel registered (e.g. a manual trigger) - bootstraps a cursor if
    needed and just processes whatever accumulated since then.

    Cost note: only skips reindexing when Drive's own modifiedTime is
    unchanged (see KnowledgeStore.indexed_modified_time) - this reliably catches
    pure permission/sharing/star changes (documented not to bump
    modifiedTime), but Google doesn't precisely document whether a bare
    rename bumps modifiedTime, so treat this as a partial optimization,
    not a guarantee against every non-content churn case.

    Failure handling: the new cursor is saved only after every change has
    been applied. Files that fail to re-index go into a Redis retry set and
    are forced through on the next run, so one bad file never blocks the
    cursor and is never silently dropped.
    """
    settings = get_settings()
    r = get_redis_client()
    service = client.api()

    page_token = r.get(PAGE_TOKEN_KEY)
    if not page_token:
        page_token = client.get_start_page_token()

    folder_ids = client.list_folder_ids()
    retry_file_ids: set[str] = set(r.smembers(RETRY_KEY))  # type: ignore[arg-type]
    updated_file_ids: set[str] = set(retry_file_ids)
    removed_file_ids: set[str] = set()
    change_modified_times: dict[str, str] = {}
    new_start_page_token: str | None = None

    try:
        while page_token:
            kwargs: dict[str, Any] = dict(
                pageToken=page_token,
                fields="nextPageToken, newStartPageToken, "
                "changes(fileId, removed, file(id, name, mimeType, trashed, parents, modifiedTime))",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            if settings.google_drive_shared_drive_id:
                kwargs["driveId"] = settings.google_drive_shared_drive_id
            result = service.changes().list(**kwargs).execute()

            for change in result.get("changes", []):
                file_id = change.get("fileId")
                if not file_id:
                    continue
                file_meta = change.get("file") or {}
                is_removed = change.get("removed", False) or file_meta.get("trashed", False)

                if is_removed:
                    # Hard deletes often omit `file` entirely, so there are no
                    # parents to check - always attempt the delete; it's a no-op
                    # if we never indexed this file.
                    updated_file_ids.discard(file_id)
                    removed_file_ids.add(file_id)
                    continue

                if file_meta.get("mimeType") == FOLDER_MIME_TYPE:
                    # A folder itself changed (renamed/moved) - invalidate the
                    # cached tree so real membership changes aren't missed.
                    folder_ids = client.list_folder_ids(use_cache=False)
                    continue

                parents = set(file_meta.get("parents") or [])
                in_scope = bool(folder_ids & parents)

                # In-scope files get delete-then-reinsert below (handles content
                # updates and renames). Out-of-scope files just get the delete
                # (handles files moved OUT of the watched tree) - so every
                # in-scope/removed classification below routes through a delete
                # either way, and only in-scope files get reinserted after.
                updated_file_ids.discard(file_id)
                removed_file_ids.discard(file_id)
                if in_scope:
                    updated_file_ids.add(file_id)
                    if file_meta.get("modifiedTime"):
                        change_modified_times[file_id] = file_meta["modifiedTime"]
                else:
                    removed_file_ids.add(file_id)

            page_token = result.get("nextPageToken")
            if not page_token:
                new_start_page_token = result.get("newStartPageToken")
    except Exception as e:
        logger.exception("changes.list failed during sync")
        record_last_sync(status="error", error=str(e))
        raise

    for file_id in removed_file_ids:
        store.delete_file(file_id)

    reindex_errors: list[str] = []
    failed_file_ids: set[str] = set()
    skipped_unchanged: list[str] = []
    for file_id in updated_file_ids:
        new_modified_time = change_modified_times.get(file_id)
        indexed_modified_time = store.indexed_modified_time(file_id) if new_modified_time else None
        is_retry = file_id in retry_file_ids
        if (
            not is_retry
            and new_modified_time
            and indexed_modified_time
            and new_modified_time == indexed_modified_time
        ):
            # Drive reported no modifiedTime change - most likely a
            # metadata-only event (permission/sharing change, star, etc,
            # which are documented not to bump modifiedTime). Not
            # guaranteed to catch every non-content change (e.g. whether
            # a rename always bumps modifiedTime isn't precisely
            # documented by Google), so treat this as a cost-saving skip
            # for the common case, not a correctness guarantee.
            skipped_unchanged.append(file_id)
            continue
        try:
            documents = ingest.load_documents(client, file_ids=[file_id])
            store.replace_file(file_id, ingest.chunk_documents(documents))
        except Exception as e:
            logger.exception("Failed to reindex changed file %s", file_id)
            reindex_errors.append(f"{file_id}: {e}")
            failed_file_ids.add(file_id)

    pipe = r.pipeline()
    pipe.delete(RETRY_KEY)
    if failed_file_ids:
        pipe.sadd(RETRY_KEY, *failed_file_ids)
    if new_start_page_token:
        pipe.set(PAGE_TOKEN_KEY, new_start_page_token)
    pipe.execute()

    summary = {
        "changed_count": len(updated_file_ids) + len(removed_file_ids),
        "files_updated": sorted(updated_file_ids - set(skipped_unchanged) - failed_file_ids),
        "files_removed": sorted(removed_file_ids),
        "skipped_unchanged": sorted(skipped_unchanged),
        "errors": reindex_errors,
        "retry_pending": sorted(failed_file_ids),
    }
    record_last_sync(status="ok" if not reindex_errors else "partial", **summary)
    return summary
