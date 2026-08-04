from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf


def fetch_usd_hkd_rate() -> float:
    """Fetch latest USD/HKD FX rate; fall back to a conservative default."""
    try:
        ticker = yf.Ticker("HKD=X")
        hist = ticker.history(period="5d")
        if hist.empty:
            raise ValueError("empty FX history")
        rate = float(hist["Close"].dropna().iloc[-1])
        if rate <= 0:
            raise ValueError(f"invalid FX rate: {rate}")
        return rate
    except Exception:
        # Approximate peg; used only if Yahoo is unreachable
        return 7.85


def fetch_price_history(
    tickers: list[str],
    lookback_days: int,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Download OHLCV for tickers and return a tidy DataFrame:
    date, ticker, open, high, low, close, volume, adj_close
    """
    # yfinance period strings: use max when we need > 1y of daily bars
    days = max(lookback_days + 30, 60)
    if days > 360:
        period = "2y"
    else:
        period = f"{days}d"
    data = yf.download(
        tickers=tickers,
        period=period,
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    frames: list[pd.DataFrame] = []
    if len(tickers) == 1:
        df = data.copy()
        df = df.reset_index()
        df["ticker"] = tickers[0]
        frames.append(_normalize_ohlcv(df))
    else:
        for ticker in tickers:
            try:
                part = data[ticker].copy()
            except (KeyError, TypeError):
                continue
            if part.dropna(how="all").empty:
                continue
            part = part.reset_index()
            part["ticker"] = ticker
            frames.append(_normalize_ohlcv(part))

    if not frames:
        raise RuntimeError("No price data downloaded for universe")

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        out.to_csv(raw_dir / f"prices_{stamp}.csv", index=False)

    return out


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename)
    keep = ["date", "ticker", "open", "high", "low", "close", "volume", "adj_close"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[keep]
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume", "adj_close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["close"])
