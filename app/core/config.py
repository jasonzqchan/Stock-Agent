import os
from dataclasses import dataclass
from functools import lru_cache


def get_env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    return value


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str | None
    chroma_dir: str
    upload_dir: str
    ingest_sources_dir: str
    log_level: str
    cache_ttl_seconds: int
    scheduled_ingest_enabled: bool
    scheduled_ingest_minutes: int
    scheduled_ingest_urls: list[str]
    default_market: str
    allowed_markets: set[str]
    llm_model: str
    llm_fallback_model: str
    llm_temperature: float
    max_tokens: int
    max_context_docs: int
    max_history_records: int
    enable_fallback: bool


def load_config() -> AppConfig:
    scheduled_urls = [
        url.strip()
        for url in (get_env("SCHEDULED_INGEST_URLS", "") or "").split(",")
        if url.strip()
    ]
    return AppConfig(
        openai_api_key=get_env("OPENAI_API_KEY"),
        chroma_dir=get_env("CHROMA_DIR", "data/chroma") or "data/chroma",
        upload_dir=get_env("UPLOAD_DIR", "data/uploads") or "data/uploads",
        ingest_sources_dir=get_env("INGEST_SOURCES_DIR", "data/ingest_sources")
        or "data/ingest_sources",
        log_level=get_env("LOG_LEVEL", "INFO") or "INFO",
        cache_ttl_seconds=int(get_env("CACHE_TTL_SECONDS", "300") or "300"),
        scheduled_ingest_enabled=(get_env("SCHEDULED_INGEST_ENABLED", "false") or "false").lower()
        == "true",
        scheduled_ingest_minutes=int(get_env("SCHEDULED_INGEST_MINUTES", "60") or "60"),
        scheduled_ingest_urls=scheduled_urls,
        default_market=get_env("DEFAULT_MARKET", "US") or "US",
        allowed_markets={"US", "HK", "CN_SH", "CN_SZ"},
        llm_model=get_env("LLM_MODEL", "gpt-5.2-chat-latest") or "gpt-5.2-chat-latest",
        llm_fallback_model=get_env("LLM_FALLBACK_MODEL", "gpt-5-mini") or "gpt-5-mini",
        llm_temperature=float(get_env("LLM_TEMPERATURE", "0.2") or "0.2"),
        max_tokens=int(get_env("MAX_TOKENS", "4000") or "4000"),
        max_context_docs=int(get_env("MAX_CONTEXT_DOCS", "4") or "4"),
        max_history_records=int(get_env("MAX_HISTORY_RECORDS", "60") or "60"),
        enable_fallback=(get_env("ENABLE_FALLBACK", "true") or "true").lower() == "true",
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()
