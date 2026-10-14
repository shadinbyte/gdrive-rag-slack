"""FastAPI application entrypoint: wires the feature modules together."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

from app.config import get_settings
from app.knowledge_store import get_knowledge_store
from app.modules.chat.routes import router as chat_router
from app.modules.chat.service import get_graph
from app.modules.documents import scheduler
from app.modules.documents.routes import router as documents_router
from app.modules.health.routes import router as health_router
from app.modules.slack import service as slack_service
from app.modules.slack.routes import router as slack_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting gdrive-rag-slack")
    logger.info("Chroma persist dir: %s", settings.chroma_persist_dir)

    if not settings.admin_api_key:
        logger.warning(
            "ADMIN_API_KEY is not set - /index, /reset, /drive/watch/start, /drive/sync are "
            "UNAUTHENTICATED. Fine for local dev; set ADMIN_API_KEY before exposing this "
            "backend beyond a private network."
        )

    get_graph()

    slack_service.resolve_bot_identity()

    if settings.drive_webhook_url:
        scheduler.start()
        # The renewal job also runs once immediately at startup (see
        # scheduler.start()), which registers a channel if none exists yet -
        # no separate "first-time setup" path needed.
    else:
        logger.info("drive_webhook_url not set - Drive push notifications disabled")

    yield
    scheduler.shutdown()
    try:
        get_knowledge_store().close()
        logger.info("Chroma client closed cleanly")
    except Exception as e:
        logger.warning("Error during shutdown: %s", e)
    logger.info("Shutting down")


app = FastAPI(
    title="GDrive RAG Slack",
    description="Enterprise Google Drive AI Knowledge Base (Slack-Native)",
    version=version("gdrive-rag-slack"),
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(slack_router)
