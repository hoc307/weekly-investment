from __future__ import annotations

import numpy as np
import pandas as pd


def build_ranked_candidates(
    technical: pd.DataFrame,
    sentiment: pd.DataFrame,
    weights: dict[str, float],
    min_price_usd: float,
    max_price_usd: float,
    min_avg_dollar_volume: float,
) -> pd.DataFrame:
    """
    Merge market + news features into a composite buy score and rank tickers.
    """
    df = technical.merge(sentiment, on="ticker", how="left")
    for col, default in {
        "article_count": 0,
        "sentiment_mean": 0.0,
        "sentiment_pos_share": 0.0,
        "sentiment_neg_share": 0.0,
        "sentiment_score": 0.5,  # neutral when no news
    }.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    # Liquidity / price filters
    df = df[
        (df["price_usd"] >= min_price_usd)
        & (df["price_usd"] <= max_price_usd)
        & (df["avg_dollar_volume_20d"] >= min_avg_dollar_volume)
    ].copy()

    if df.empty:
        return df

    df["momentum_score"] = _minmax(_blend_momentum(df["ret_1w"], df["ret_1m"], df["rsi_14"]))
    df["trend_component"] = df["trend_score"].clip(0, 1)
    # Lower realized vol is better for a small weekly allocation
    df["volatility_component"] = 1.0 - _minmax(df["realized_vol_20d"].clip(lower=0))
    df["volume_component"] = _minmax(np.log1p(df["volume_surge"].clip(lower=0)))

    w = weights
    df["composite_score"] = (
        w.get("sentiment", 0.35) * df["sentiment_score"]
        + w.get("momentum", 0.25) * df["momentum_score"]
        + w.get("trend", 0.20) * df["trend_component"]
        + w.get("volatility_penalty", 0.10) * df["volatility_component"]
        + w.get("volume_surge", 0.10) * df["volume_component"]
    )

    # Mild confidence bump when there is enough news coverage
    coverage_boost = np.minimum(df["article_count"] / 5.0, 1.0) * 0.03
    df["composite_score"] = (df["composite_score"] + coverage_boost).clip(0, 1)

    df["rank"] = df["composite_score"].rank(ascending=False, method="dense").astype(int)
    return df.sort_values(["composite_score", "sentiment_score"], ascending=False).reset_index(
        drop=True
    )


def _blend_momentum(ret_1w: pd.Series, ret_1m: pd.Series, rsi: pd.Series) -> pd.Series:
    # Prefer positive short/medium momentum but penalize overbought RSI > 75
    raw = 0.45 * ret_1w.fillna(0) + 0.45 * ret_1m.fillna(0) + 0.10 * ((rsi - 50) / 50.0)
    overbought = (rsi > 75).astype(float) * 0.15
    return raw - overbought


def _minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    lo, hi = float(s.min()), float(s.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return (s - lo) / (hi - lo)
