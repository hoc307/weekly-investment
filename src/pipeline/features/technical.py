from __future__ import annotations

import numpy as np
import pandas as pd


def build_technical_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute latest technical signals per ticker from OHLCV history.
    Returns one row per ticker with momentum, trend, volatility, volume metrics.
    """
    rows: list[dict] = []
    for ticker, g in prices.groupby("ticker"):
        g = g.sort_values("date").copy()
        if len(g) < 20:
            continue

        close = g["close"].astype(float)
        volume = g["volume"].astype(float).fillna(0.0)
        high = g["high"].astype(float)
        low = g["low"].astype(float)

        ret_1w = _pct_change(close, 5)
        ret_1m = _pct_change(close, 21)
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(min(50, len(close))).mean()
        rsi = _rsi(close, 14)
        atr = _atr(high, low, close, 14)
        vol_20 = close.pct_change().rolling(20).std() * np.sqrt(252)
        dollar_vol = (close * volume).rolling(20).mean()
        vol_surge = volume.iloc[-1] / max(volume.rolling(20).mean().iloc[-1], 1.0)

        last_close = float(close.iloc[-1])
        last_sma20 = float(sma_20.iloc[-1]) if pd.notna(sma_20.iloc[-1]) else last_close
        last_sma50 = float(sma_50.iloc[-1]) if pd.notna(sma_50.iloc[-1]) else last_close
        trend_score = 0.0
        if last_close > last_sma20:
            trend_score += 0.5
        if last_sma20 > last_sma50:
            trend_score += 0.5
        if last_close > last_sma50:
            trend_score += 0.25
        trend_score = min(trend_score, 1.0)

        rows.append(
            {
                "ticker": ticker,
                "as_of": g["date"].iloc[-1],
                "price_usd": last_close,
                "ret_1w": ret_1w,
                "ret_1m": ret_1m,
                "rsi_14": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
                "atr_pct": float(atr.iloc[-1] / last_close) if pd.notna(atr.iloc[-1]) else 0.02,
                "realized_vol_20d": float(vol_20.iloc[-1]) if pd.notna(vol_20.iloc[-1]) else 0.25,
                "avg_dollar_volume_20d": float(dollar_vol.iloc[-1])
                if pd.notna(dollar_vol.iloc[-1])
                else 0.0,
                "volume_surge": float(vol_surge) if np.isfinite(vol_surge) else 1.0,
                "trend_score": trend_score,
            }
        )

    return pd.DataFrame(rows)


def _pct_change(series: pd.Series, periods: int) -> float:
    if len(series) <= periods:
        return 0.0
    prev = float(series.iloc[-(periods + 1)])
    if prev == 0:
        return 0.0
    return float(series.iloc[-1] / prev - 1.0)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()
