"""Google Drive API client: service-account auth, folder tree, push-notification watch.

Owns nothing about the index. Ingestion lives in ingest.py, change syncing in
sync.py, and the Chroma store in app.knowledge_store.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.oauth2 import service_account
from googleapiclient.discovery import build

from app.config import get_settings
from app.core.crypto import decrypt_file_to_bytes
from app.core.redis_client import get_redis_client
from app.modules.documents.sync_state import CHANNEL_KEY, PAGE_TOKEN_KEY

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"


class DriveClient:
    """Google Drive authentication, folder listing and watch-channel management."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._credentials = None
        self._sa_info: dict | None = None
        self._drive_service = None

    def _load_credentials(self):
        if self._credentials is not None:
            return self._credentials

        sa_path = Path(self.settings.google_service_account_json)
        if not sa_path.exists():
            raise FileNotFoundError(
                f"Service account JSON not found at {sa_path}. "
                "Share the target Drive folder with the service account email."
            )

        if self.settings.service_account_encrypted:
            if not self.settings.fernet_key:
                raise ValueError(
                    "SERVICE_ACCOUNT_ENCRYPTED is true but FERNET_KEY is not set - "
                    "cannot decrypt the service account file."
                )
            try:
                raw = decrypt_file_to_bytes(sa_path)
            except ValueError as e:
                raise ValueError(f"Could not decrypt service account file: {e}") from e
        else:
            raw = sa_path.read_bytes()

        try:
            info = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid service account JSON: {e}") from e

        self._credentials = service_account.Credentials.from_service_account_info(
            info, scopes=SCOPES
        )
        # Keep the parsed key dict too: GoogleDriveReader's auth wants the raw
        # service-account dict (service_account_key=...), not a Credentials
        # object - see load_documents().
        self._sa_info = info
        return self._credentials

    def get_sa_info(self) -> dict:
        """Parsed (and Fernet-decrypted, if applicable) service-account key dict."""
        if self._sa_info is None:
            self._load_credentials()  # parses and caches self._sa_info
        if self._sa_info is None:  # pragma: no cover - _load_credentials always sets it
            raise ValueError("Service account info was not loaded")
        return self._sa_info

    def api(self):
        if self._drive_service is not None:
            return self._drive_service
        creds = self._load_credentials()
        self._drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._drive_service


    def list_folder_ids(self, root_folder_id: str | None = None, *, use_cache: bool = True) -> set[str]:
        """
        Recursively list every subfolder ID under root_folder_id (inclusive
        of the root). changes.list() reports each changed file's immediate
        `parents`, not its full path, so incoming changes are matched
        against this set to filter out files the service account can see
        but that live outside the indexed folder tree. This mirrors
        GoogleDriveReader's own recursive folder walk (see
        llama_index.readers.google.drive.base._get_fileids_meta), so a file
        full_index() would pick up is exactly a file this set will include.
        """
        root_folder_id = root_folder_id or self.settings.google_drive_folder_id
        if not root_folder_id:
            return set()

        cache_key = f"drive:sync:folder_ids:{root_folder_id}"
        if use_cache:
            try:
                cached = get_redis_client().get(cache_key)
                if cached:
                    # redis-py stub gap (see core/rate_limit.py for full explanation):
                    # sync client always returns str here (decode_responses=True).
                    return set(json.loads(cached))
            except Exception as e:
                logger.warning("Folder-ID cache read failed (%s); walking live", e)

        service = self.api()
        all_ids = {root_folder_id}
        frontier = [root_folder_id]

        while frontier:
            parent_id = frontier.pop()
            page_token = None
            while True:
                kwargs: dict[str, Any] = dict(
                    q=f"'{parent_id}' in parents and mimeType='{FOLDER_MIME_TYPE}' and trashed=false",
                    fields="nextPageToken, files(id)",
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                if self.settings.google_drive_shared_drive_id:
                    kwargs["driveId"] = self.settings.google_drive_shared_drive_id
                    kwargs["corpora"] = "drive"
                result = service.files().list(**kwargs).execute()
                for f in result.get("files", []):
                    if f["id"] not in all_ids:
                        all_ids.add(f["id"])
                        frontier.append(f["id"])
                page_token = result.get("nextPageToken")
                if not page_token:
                    break

        try:
            get_redis_client().set(
                cache_key, json.dumps(list(all_ids)), ex=self.settings.drive_folder_cache_ttl_seconds
            )
        except Exception as e:
            logger.warning("Folder-ID cache write failed: %s", e)

        return all_ids

    def get_start_page_token(self) -> str:
        service = self.api()
        kwargs: dict[str, Any] = {"supportsAllDrives": True}
        if self.settings.google_drive_shared_drive_id:
            kwargs["driveId"] = self.settings.google_drive_shared_drive_id
        result = service.changes().getStartPageToken(**kwargs).execute()
        return result["startPageToken"]

    def start_watch(self, webhook_url: str | None = None) -> dict[str, Any]:
        """
        Register a new changes.watch() notification channel. Google caps
        expiration at 604800s (7 days) for changes (vs. 86400s/1 day for
        files.watch, which we don't use); defaults to 3600s if omitted.
        Source: https://developers.google.com/workspace/drive/api/guides/push
        """
        webhook_url = webhook_url or self.settings.drive_webhook_url
        if not webhook_url:
            raise ValueError("drive_webhook_url is not configured")

        service = self.api()
        r = get_redis_client()

        # redis-py stub gap (see core/rate_limit.py for full explanation): sync
        # client always returns str|None here (decode_responses=True), never
        # Awaitable - the `or` fallback guarantees page_token is str either way.
        page_token: str = r.get(PAGE_TOKEN_KEY) or self.get_start_page_token()  # type: ignore[assignment]

        channel_id = str(uuid.uuid4())
        expiration_ms = int(time.time() * 1000) + self.settings.drive_watch_max_expiration_seconds * 1000

        body = {
            "id": channel_id,
            "type": "web_hook",
            "address": webhook_url,
            "token": self.settings.google_drive_channel_token,
            "expiration": str(expiration_ms),
        }
        kwargs: dict[str, Any] = dict(
            pageToken=page_token, body=body, supportsAllDrives=True, includeItemsFromAllDrives=True
        )
        if self.settings.google_drive_shared_drive_id:
            kwargs["driveId"] = self.settings.google_drive_shared_drive_id

        response = service.changes().watch(**kwargs).execute()

        channel_info = {
            "id": response["id"],
            "resource_id": response["resourceId"],
            "expiration_ms": int(response.get("expiration", expiration_ms)),
        }
        r.set(CHANNEL_KEY, json.dumps(channel_info))
        r.set(PAGE_TOKEN_KEY, page_token)
        logger.info(
            "Drive watch channel registered: %s (expires %s)",
            channel_info["id"],
            datetime.fromtimestamp(channel_info["expiration_ms"] / 1000, tz=UTC).isoformat(),
        )
        return channel_info

    def stop_watch(self) -> None:
        """Best-effort: an already-expired/stopped channel returns 404, which is fine to ignore."""
        r = get_redis_client()
        raw = r.get(CHANNEL_KEY)
        if not raw:
            return
        channel_info = json.loads(raw)  # redis-py stub gap, see core/rate_limit.py
        service = self.api()
        try:
            service.channels().stop(
                body={"id": channel_info["id"], "resourceId": channel_info["resource_id"]}
            ).execute()
        except Exception as e:
            logger.info("Could not explicitly stop old watch channel (likely already expired): %s", e)
        finally:
            r.delete(CHANNEL_KEY)

    def renew_watch_if_needed(
        self, webhook_url: str | None = None, renew_within_seconds: int | None = None
    ) -> bool:
        """Called periodically by modules/documents/scheduler.py. Returns True if a renewal actually happened."""
        renew_within_seconds = (
            renew_within_seconds
            if renew_within_seconds is not None
            else self.settings.drive_watch_renew_before_seconds
        )
        r = get_redis_client()
        raw = r.get(CHANNEL_KEY)

        if raw:
            channel_info = json.loads(raw)  # redis-py stub gap, see core/rate_limit.py
            seconds_left = channel_info["expiration_ms"] / 1000 - time.time()
            if seconds_left > renew_within_seconds:
                return False
            self.stop_watch()

        self.start_watch(webhook_url=webhook_url)
        return True


_client: DriveClient | None = None


def get_drive_client() -> DriveClient:
    global _client
    if _client is None:
        _client = DriveClient()
    return _client
