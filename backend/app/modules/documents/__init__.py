"""Documents feature: Drive ingestion, incremental sync and admin routes."""

from app.modules.documents.sync_state import get_last_sync_status

__all__ = ["get_last_sync_status"]
