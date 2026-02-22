from functools import lru_cache

from app.core.config import get_config
from app.domains.stock.api.handlers import ApiHandler
from app.domains.stock.data.ingest import DocumentIngestor
from app.domains.stock.services.agent import build_agent_with_fallback, StockAgent
from app.domains.stock.services.market import MarketResolver


@lru_cache(maxsize=1)
def get_agent() -> StockAgent:
    return build_agent_with_fallback()


@lru_cache(maxsize=1)
def get_market_resolver() -> MarketResolver:
    config = get_config()
    return MarketResolver(default_market=config.default_market, allowed_markets=config.allowed_markets)


@lru_cache(maxsize=1)
def get_document_ingestor() -> DocumentIngestor:
    return DocumentIngestor()


@lru_cache(maxsize=1)
def get_api_handler() -> ApiHandler:
    return ApiHandler(
        agent=get_agent(),
        market_resolver=get_market_resolver(),
        ingestor=get_document_ingestor(),
    )
