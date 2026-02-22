import hashlib
import logging
from typing import Optional

from app.core.config import get_config
from app.domains.stock.data.ingest import DocumentIngestor, save_upload
from app.domains.stock.services.agent import StockAgent
from app.domains.stock.services.market import MarketResolver
from app.domains.stock.services.tools import TTLCache

logger = logging.getLogger(__name__)


class ApiHandler:
    def __init__(
        self,
        agent: StockAgent,
        market_resolver: MarketResolver,
        ingestor: DocumentIngestor,
        enable_query_cache: bool = True,
    ) -> None:
        self.agent = agent
        self.market_resolver = market_resolver
        self.ingestor = ingestor
        self.enable_query_cache = enable_query_cache
        config = get_config()
        self._query_cache = TTLCache(ttl_seconds=config.cache_ttl_seconds)

    def _normalize_query(self, query: str) -> str:
        return query.lower().strip()

    def _compute_cache_key(self, query: str, market: str) -> str:
        normalized = self._normalize_query(query)
        key_str = f"{normalized}:{market}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def ask(self, query: str, market: Optional[str] = None) -> dict:
        market_value = self.market_resolver.normalize_market(market)

        if self.enable_query_cache:
            cache_key = self._compute_cache_key(query, market_value)
            cached = self._query_cache.get(cache_key)
            if cached:
                logger.info(f"Cache hit for query: {query[:50]}...")
                return {"answer": cached, "market": market_value, "cached": True}

        prompt = f"[market={market_value}] {query}"
        result = self.agent.invoke_with_fallback({"input": prompt})
        answer = result.get("output", "")

        if self.enable_query_cache and answer:
            cache_key = self._compute_cache_key(query, market_value)
            self._query_cache.set(cache_key, answer)
            logger.info(f"Cached response for query: {query[:50]}...")

        return {"answer": answer, "market": market_value, "cached": False}

    def ingest_upload(self, filename: str, content: bytes) -> dict:
        saved_path = save_upload(filename, content)
        count = self.ingestor.ingest_path(saved_path)
        return {"message": "File ingested", "chunks_added": count, "path": saved_path}

    def ingest_path(self, path: str) -> dict:
        count = self.ingestor.ingest_path(path)
        return {"message": "Path ingested", "chunks_added": count, "path": path}

    def get_knowledge_base_stats(self) -> dict:
        return self.ingestor.get_collection_stats()

    def clear_knowledge_base(self) -> dict:
        success = self.ingestor.clear_collection()
        if success:
            return {"message": "Knowledge base cleared successfully"}
        else:
            return {"message": "Failed to clear knowledge base", "error": True}
