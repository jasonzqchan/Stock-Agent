import logging

from fastapi import FastAPI
from apscheduler.schedulers.background import BackgroundScheduler

from app.domains.stock.api.routes import router
from app.core.logging import setup_logging
from app.core.config import get_config
from app.domains.stock.data.fetcher import fetch_and_ingest_sources

app = FastAPI(title="Stock Market Q&A Agent")
app.include_router(router)


@app.on_event("startup")
def on_startup() -> None:
    setup_logging()
    logger = logging.getLogger("app")
    logger.info("Starting application")

    config = get_config()
    if config.scheduled_ingest_enabled:
        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(fetch_and_ingest_sources, "interval", minutes=config.scheduled_ingest_minutes)
        scheduler.start()
        logger.info("Scheduled ingestion enabled every %s minutes", config.scheduled_ingest_minutes)
