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
    sectors: dict[str, str] | None = None,
    require_uptrend: bool = True,
    min_composite_score: float = 0.0,
    weekly_budget_usd: float | None = None,
) -> pd.DataFrame:
    """
    Merge market + news features into a risk-adjusted composite score and rank.
    """
    sectors = sectors or {}
    df = technical.merge(sentiment, on="ticker", how="left")
    for col, default in {
        "article_count": 0,
        "sentiment_mean": 0.0,
        "sentiment_pos_share": 0.0,
        "sentiment_neg_share": 0.0,
        "sentiment_score": 0.5,
        "risk_adj_momentum": 0.0,
    }.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    df["sector"] = df["ticker"].map(lambda t: sectors.get(str(t), "Other"))

    df = df[
        (df["price_usd"] >= min_price_usd)
        & (df["price_usd"] <= max_price_usd)
        & (df["avg_dollar_volume_20d"] >= min_avg_dollar_volume)
    ].copy()

    if require_uptrend and not df.empty:
        df = df[df["trend_score"] >= 0.5].copy()

    if df.empty:
        return df

    # Prefer names that are actually purchasable with the weekly tranche
    if weekly_budget_usd is not None and weekly_budget_usd > 0:
        df = df[df["price_usd"] <= weekly_budget_usd * 0.95].copy()
    if df.empty:
        return df

    df["momentum_score"] = _minmax(_blend_momentum(df["ret_1w"], df["ret_1m"], df["rsi_14"]))
    df["ram_score"] = _minmax(df["risk_adj_momentum"])
    df["trend_component"] = df["trend_score"].clip(0, 1)
    df["volatility_component"] = 1.0 - _minmax(df["realized_vol_20d"].clip(lower=0))
    df["volume_component"] = _minmax(np.log1p(df["volume_surge"].clip(lower=0)))

    w = weights
    df["composite_score"] = (
        w.get("sentiment", 0.22) * df["sentiment_score"]
        + w.get("momentum", 0.18) * df["momentum_score"]
        + w.get("risk_adjusted_momentum", 0.25) * df["ram_score"]
        + w.get("trend", 0.20) * df["trend_component"]
        + w.get("volatility_penalty", 0.10) * df["volatility_component"]
        + w.get("volume_surge", 0.05) * df["volume_component"]
    )

    coverage_boost = np.minimum(df["article_count"] / 5.0, 1.0) * 0.02
    df["composite_score"] = (df["composite_score"] + coverage_boost).clip(0, 1)

    if min_composite_score > 0:
        df = df[df["composite_score"] >= min_composite_score].copy()

    if df.empty:
        return df

    df["rank"] = df["composite_score"].rank(ascending=False, method="dense").astype(int)
    return df.sort_values(
        ["composite_score", "ram_score", "sentiment_score"], ascending=False
    ).reset_index(drop=True)


def _blend_momentum(ret_1w: pd.Series, ret_1m: pd.Series, rsi: pd.Series) -> pd.Series:
    raw = 0.45 * ret_1w.fillna(0) + 0.45 * ret_1m.fillna(0) + 0.10 * ((rsi - 50) / 50.0)
    overbought = (rsi > 75).astype(float) * 0.15
    return raw - overbought


def _minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    lo, hi = float(s.min()), float(s.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return (s - lo) / (hi - lo)
