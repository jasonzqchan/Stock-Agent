import pandas as pd
import numpy as np


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def compute_bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> dict:
    sma = _sma(close, window)
    std = close.rolling(window=window).std()
    upper = sma + (std * num_std)
    lower = sma - (std * num_std)

    return {
        "bb_upper": float(upper.iloc[-1]) if not pd.isna(upper.iloc[-1]) else None,
        "bb_middle": float(sma.iloc[-1]) if not pd.isna(sma.iloc[-1]) else None,
        "bb_lower": float(lower.iloc[-1]) if not pd.isna(lower.iloc[-1]) else None,
    }


def compute_atr(df: pd.DataFrame, window: int = 14) -> float:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()

    return float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else None


def compute_obv(df: pd.DataFrame) -> float:
    if "Volume" not in df.columns:
        return None

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    return float(obv.iloc[-1]) if not pd.isna(obv.iloc[-1]) else None


def compute_indicators(df: pd.DataFrame) -> dict:
    if df.empty or "Close" not in df.columns:
        return {"error": "No price data available for indicators."}

    close = df["Close"].astype(float)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))

    ema_12 = _ema(close, 12)
    ema_26 = _ema(close, 26)
    macd = ema_12 - ema_26
    signal = _ema(macd, 9)
    macd_histogram = macd - signal

    bb = compute_bollinger_bands(close)

    atr = None
    obv = None
    avg_volume = None

    if all(col in df.columns for col in ["High", "Low"]):
        atr = compute_atr(df)

    if "Volume" in df.columns:
        obv = compute_obv(df)
        volume = df["Volume"].astype(float)
        avg_volume = float(volume.tail(20).mean()) if len(volume) >= 20 else None

    latest = df.iloc[-1]
    result = {
        "latest_close": float(latest["Close"]),
        "rsi_14": float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None,
        "ema_12": float(ema_12.iloc[-1]) if not pd.isna(ema_12.iloc[-1]) else None,
        "ema_26": float(ema_26.iloc[-1]) if not pd.isna(ema_26.iloc[-1]) else None,
        "macd": float(macd.iloc[-1]) if not pd.isna(macd.iloc[-1]) else None,
        "macd_signal": float(signal.iloc[-1]) if not pd.isna(signal.iloc[-1]) else None,
        "macd_histogram": float(macd_histogram.iloc[-1]) if not pd.isna(macd_histogram.iloc[-1]) else None,
    }

    result.update(bb)

    if atr is not None:
        result["atr_14"] = atr

    if obv is not None:
        result["obv"] = obv

    if avg_volume is not None:
        result["avg_volume_20"] = avg_volume

    return result
