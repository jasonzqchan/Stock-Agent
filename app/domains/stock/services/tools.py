import json
import logging
import time
from functools import lru_cache
from typing import Optional

import yfinance as yf
from langchain_core.tools import tool

from app.core.config import get_config
from app.domains.stock.services.market import MarketResolver
from app.domains.stock.services.retriever import Retriever
from app.utils.indicators import compute_indicators

logger = logging.getLogger(__name__)


class TTLCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> Optional[str]:
        cached = self._store.get(key)
        if not cached:
            return None
        expires_at, value = cached
        if time.time() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: str) -> None:
        self._store[key] = (time.time() + self.ttl_seconds, value)


class StockService:
    def __init__(self, cache: TTLCache, market_resolver: MarketResolver, retriever: Retriever) -> None:
        self._cache = cache
        self._market_resolver = market_resolver
        self._retriever = retriever

    def _get_cached(self, key: str) -> Optional[str]:
        return self._cache.get(key)

    def _set_cached(self, key: str, value: str) -> None:
        self._cache.set(key, value)

    def get_price_payload(self, symbol: str, market: str) -> str:
        try:
            normalized = self._market_resolver.normalize_symbol(symbol, market)
            market_value = self._market_resolver.normalize_market(market)
            cache_key = f"price:{normalized}"
            cached = self._get_cached(cache_key)
            if cached:
                logger.debug(f"Cache hit for price: {normalized}")
                return cached

            logger.info(f"Fetching price for {normalized}")
            ticker = yf.Ticker(normalized)
            history = ticker.history(period="1d", interval="1d")
            if history.empty:
                logger.warning(f"No price data returned for {normalized}")
                return json.dumps({"symbol": normalized, "error": "No price data returned."})

            latest_close = float(history["Close"].iloc[-1])
            payload = json.dumps({"symbol": normalized, "latest_close": latest_close, "market": market_value})
            self._set_cached(cache_key, payload)
            logger.info(f"Successfully fetched price for {normalized}: {latest_close}")
            return payload
        except Exception as e:
            logger.error(f"Error fetching price for {symbol}: {str(e)}")
            return json.dumps({"symbol": symbol, "error": f"Failed to fetch price: {str(e)}"})

    def get_history_payload(self, symbol: str, period: str, interval: str, market: str) -> str:
        try:
            normalized = self._market_resolver.normalize_symbol(symbol, market)
            market_value = self._market_resolver.normalize_market(market)
            cache_key = f"history:{normalized}:{period}:{interval}"
            cached = self._get_cached(cache_key)
            if cached:
                logger.debug(f"Cache hit for history: {normalized}")
                return cached

            logger.info(f"Fetching history for {normalized} (period={period}, interval={interval})")
            ticker = yf.Ticker(normalized)
            history = ticker.history(period=period, interval=interval)
            if history.empty:
                logger.warning(f"No historical data returned for {normalized}")
                return json.dumps({"symbol": normalized, "error": "No historical data returned."})

            config = get_config()
            history = history.tail(config.max_history_records)
            records = history.reset_index()[["Date", "Close"]].to_dict(orient="records")
            payload = json.dumps(
                {
                    "symbol": normalized,
                    "period": period,
                    "interval": interval,
                    "market": market_value,
                    "history": records,
                }
            )
            self._set_cached(cache_key, payload)
            logger.info(f"Successfully fetched {len(records)} history records for {normalized}")
            return payload
        except Exception as e:
            logger.error(f"Error fetching history for {symbol}: {str(e)}")
            return json.dumps({"symbol": symbol, "error": f"Failed to fetch history: {str(e)}"})

    def get_indicator_payload(self, symbol: str, period: str, interval: str, market: str) -> str:
        try:
            normalized = self._market_resolver.normalize_symbol(symbol, market)
            market_value = self._market_resolver.normalize_market(market)
            cache_key = f"indicators:{normalized}:{period}:{interval}"
            cached = self._get_cached(cache_key)
            if cached:
                logger.debug(f"Cache hit for indicators: {normalized}")
                return cached

            logger.info(f"Calculating indicators for {normalized} (period={period}, interval={interval})")
            ticker = yf.Ticker(normalized)
            history = ticker.history(period=period, interval=interval)
            if history.empty:
                logger.warning(f"No data returned for indicators for {normalized}")
                return json.dumps({"symbol": normalized, "error": "No data returned for indicators."})

            indicators = compute_indicators(history)
            if "error" in indicators:
                logger.warning(f"Error computing indicators for {normalized}: {indicators['error']}")
                return json.dumps({"symbol": normalized, **indicators})

            payload = json.dumps(
                {
                    "symbol": normalized,
                    "period": period,
                    "interval": interval,
                    "market": market_value,
                    **indicators,
                }
            )
            self._set_cached(cache_key, payload)
            logger.info(f"Successfully calculated indicators for {normalized}")
            return payload
        except Exception as e:
            logger.error(f"Error calculating indicators for {symbol}: {str(e)}")
            return json.dumps({"symbol": symbol, "error": f"Failed to calculate indicators: {str(e)}"})

    def get_context(self, query: str, k: int) -> str:
        return self._retriever.retrieve_context(query, k=k)


@lru_cache(maxsize=1)
def get_stock_service() -> StockService:
    config = get_config()
    return StockService(
        cache=TTLCache(config.cache_ttl_seconds),
        market_resolver=MarketResolver(),
        retriever=Retriever(
            max_context_docs=config.max_context_docs,
            max_tokens_per_doc=500,
        ),
    )


@tool
def get_stock_price(symbol: str, market: str = "US") -> str:
    """
    Get the latest closing price for a stock symbol.

    Fetches real-time price data from Yahoo Finance. Returns JSON with
    current price and market information.

    Args:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'TSLA')
        market: Market identifier (default: 'US')
                Options: US, HK, CN_SH, CN_SZ

    Returns:
        JSON string with latest_close, symbol, and market

    Example:
        get_stock_price("AAPL", "US")
        -> {"symbol": "AAPL", "latest_close": 192.50, "market": "US"}
    """
    return get_stock_service().get_price_payload(symbol, market)


@tool
def get_stock_history(
    symbol: str,
    period: str = "1mo",
    interval: str = "1d",
    market: str = "US",
) -> str:
    """
    Get historical price data for a stock symbol.

    Fetches historical closing prices over a specified time period.
    Useful for analyzing price trends and movements.

    Args:
        symbol: Stock ticker symbol (e.g., 'MSFT', 'GOOGL')
        period: Time period for data
                Options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max
        interval: Data interval
                  Options: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
        market: Market identifier (default: 'US')

    Returns:
        JSON string with history array of Date/Close pairs

    Example:
        get_stock_history("TSLA", period="1mo", interval="1d")
        -> {"symbol": "TSLA", "period": "1mo", "history": [...]}
    """
    return get_stock_service().get_history_payload(symbol, period, interval, market)


@tool
def calc_technical_indicators(
    symbol: str,
    period: str = "6mo",
    interval: str = "1d",
    market: str = "US",
) -> str:
    """
    Calculate comprehensive technical indicators for a stock.

    Computes multiple technical analysis indicators including momentum,
    trend, volatility, and volume metrics.

    Indicators Calculated:
    - RSI-14: Relative Strength Index (overbought >70, oversold <30)
    - EMA-12, EMA-26: Exponential Moving Averages
    - MACD: Moving Average Convergence Divergence with signal and histogram
    - Bollinger Bands: Upper, middle, lower bands (20-period, 2 std dev)
    - ATR-14: Average True Range (volatility measure)
    - OBV: On-Balance Volume (volume momentum)
    - Average Volume: 20-period average volume

    Args:
        symbol: Stock ticker symbol (e.g., 'NVDA', 'AMD')
        period: Historical period for calculation (default: '6mo')
        interval: Data interval (default: '1d')
        market: Market identifier (default: 'US')

    Returns:
        JSON string with all calculated indicators

    Example:
        calc_technical_indicators("NVDA")
        -> {"symbol": "NVDA", "rsi_14": 68.5, "macd": 2.3, "bb_upper": 510.2, ...}
    """
    return get_stock_service().get_indicator_payload(symbol, period, interval, market)


@tool
def retrieve_context_tool(query: str, k: Optional[int] = 4) -> str:
    """
    Retrieve relevant context from the knowledge base.

    Searches the vector database for analyst reports, news articles,
    and financial documents related to the query. Uses semantic search
    with OpenAI embeddings.

    Args:
        query: Search query (e.g., 'semiconductor industry trends', 'AAPL analyst rating')
        k: Number of documents to retrieve (default: 4, max: limited by config)

    Returns:
        Formatted string with retrieved documents and sources

    Example:
        retrieve_context_tool("What do analysts say about tech stocks?")
        -> "Source: tech_sector_analysis.md\nTech sector shows strong growth..."

    Note:
        - Always cite the source when using retrieved context
        - Returns "No relevant documents found" if knowledge base is empty
        - Context is automatically truncated to stay within token limits
    """
    return get_stock_service().get_context(query, k=k or 4)
