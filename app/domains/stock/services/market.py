from dataclasses import dataclass

from app.core.config import get_config


@dataclass(frozen=True)
class MarketResolver:
    default_market: str | None = None
    allowed_markets: set[str] | None = None
    suffix_map: dict[str, str] = None

    def __post_init__(self) -> None:
        config = get_config()
        object.__setattr__(
            self,
            "suffix_map",
            {
                "US": "",
                "HK": ".HK",
                "CN_SH": ".SS",
                "CN_SZ": ".SZ",
            },
        )
        if self.default_market is None:
            object.__setattr__(self, "default_market", config.default_market)
        if self.allowed_markets is None:
            object.__setattr__(self, "allowed_markets", config.allowed_markets)

    def normalize_market(self, market: str | None) -> str:
        value = (market or self.default_market).upper()
        if value not in self.allowed_markets:
            allowed = ", ".join(sorted(self.allowed_markets))
            raise ValueError(f"Unsupported market: {value}. Allowed: {allowed}")
        return value

    def normalize_symbol(self, symbol: str, market: str | None) -> str:
        market_value = self.normalize_market(market)
        suffix = self.suffix_map.get(market_value, "")
        if market_value == "US":
            return symbol
        if symbol.upper().endswith(suffix):
            return symbol
        return f"{symbol}{suffix}"
