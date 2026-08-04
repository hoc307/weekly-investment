from __future__ import annotations

import pandas as pd

from pipeline.allocate.portfolio import allocate_budget
from pipeline.features.sentiment import score_news_sentiment
from pipeline.model.scorer import build_ranked_candidates


def test_sentiment_scores_headlines():
    news = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "title": "Apple soars on record profits and strong outlook",
                "summary": "Shares jump as earnings beat expectations.",
                "published_at": "2026-08-01",
                "link": "",
                "source": "test",
            },
            {
                "ticker": "AAPL",
                "title": "Analysts upgrade Apple to buy",
                "summary": "Positive guidance lifts sentiment.",
                "published_at": "2026-08-02",
                "link": "",
                "source": "test",
            },
            {
                "ticker": "XYZ",
                "title": "Company faces lawsuit and plunging sales",
                "summary": "Outlook darkens amid fraud investigation.",
                "published_at": "2026-08-01",
                "link": "",
                "source": "test",
            },
        ]
    )
    scored = score_news_sentiment(news)
    aapl = scored.loc[scored["ticker"] == "AAPL", "sentiment_score"].iloc[0]
    xyz = scored.loc[scored["ticker"] == "XYZ", "sentiment_score"].iloc[0]
    assert aapl > xyz
    assert 0 <= aapl <= 1
    assert 0 <= xyz <= 1


def test_allocate_respects_budget_and_sector_cap():
    ranked = pd.DataFrame(
        [
            {
                "rank": 1,
                "ticker": "AAA",
                "sector": "Tech",
                "price_usd": 40.0,
                "composite_score": 0.9,
                "sentiment_score": 0.8,
                "momentum_score": 0.7,
                "ram_score": 0.8,
                "risk_adj_momentum": 0.5,
                "article_count": 3,
                "ret_1w": 0.03,
                "trend_score": 1.0,
            },
            {
                "rank": 2,
                "ticker": "BBB",
                "sector": "Tech",
                "price_usd": 35.0,
                "composite_score": 0.85,
                "sentiment_score": 0.7,
                "momentum_score": 0.6,
                "ram_score": 0.7,
                "risk_adj_momentum": 0.4,
                "article_count": 2,
                "ret_1w": 0.02,
                "trend_score": 0.75,
            },
            {
                "rank": 3,
                "ticker": "CCC",
                "sector": "Tech",
                "price_usd": 25.0,
                "composite_score": 0.8,
                "sentiment_score": 0.65,
                "momentum_score": 0.55,
                "ram_score": 0.65,
                "risk_adj_momentum": 0.3,
                "article_count": 1,
                "ret_1w": 0.01,
                "trend_score": 0.5,
            },
            {
                "rank": 4,
                "ticker": "DDD",
                "sector": "Financials",
                "price_usd": 30.0,
                "composite_score": 0.78,
                "sentiment_score": 0.6,
                "momentum_score": 0.5,
                "ram_score": 0.6,
                "risk_adj_momentum": 0.25,
                "article_count": 1,
                "ret_1w": 0.01,
                "trend_score": 0.5,
            },
        ]
    )
    budget_hkd = 2500.0
    usd_hkd = 7.8
    picks = allocate_budget(
        ranked,
        budget_hkd,
        usd_hkd,
        max_positions=4,
        max_sector_positions=2,
    )
    assert not picks.empty
    assert picks["cost_hkd"].sum() <= budget_hkd + 1e-6
    assert (picks["shares"] > 0).all()
    tech_count = int((picks["sector"] == "Tech").sum())
    assert tech_count <= 2


def test_ranker_filters_illiquid_and_downtrend():
    technical = pd.DataFrame(
        [
            {
                "ticker": "GOOD",
                "as_of": "2026-08-01",
                "price_usd": 50.0,
                "ret_1w": 0.04,
                "ret_1m": 0.08,
                "rsi_14": 58.0,
                "atr_pct": 0.02,
                "realized_vol_20d": 0.2,
                "avg_dollar_volume_20d": 50_000_000,
                "volume_surge": 1.2,
                "trend_score": 1.0,
                "risk_adj_momentum": 0.3,
            },
            {
                "ticker": "DOWN",
                "as_of": "2026-08-01",
                "price_usd": 40.0,
                "ret_1w": 0.10,
                "ret_1m": 0.20,
                "rsi_14": 60.0,
                "atr_pct": 0.03,
                "realized_vol_20d": 0.3,
                "avg_dollar_volume_20d": 50_000_000,
                "volume_surge": 2.0,
                "trend_score": 0.0,
                "risk_adj_momentum": 0.4,
            },
            {
                "ticker": "THIN",
                "as_of": "2026-08-01",
                "price_usd": 40.0,
                "ret_1w": 0.10,
                "ret_1m": 0.20,
                "rsi_14": 60.0,
                "atr_pct": 0.03,
                "realized_vol_20d": 0.3,
                "avg_dollar_volume_20d": 1_000,
                "volume_surge": 2.0,
                "trend_score": 1.0,
                "risk_adj_momentum": 0.5,
            },
        ]
    )
    sentiment = pd.DataFrame(
        [
            {
                "ticker": "GOOD",
                "article_count": 2,
                "sentiment_mean": 0.4,
                "sentiment_pos_share": 0.7,
                "sentiment_neg_share": 0.1,
                "sentiment_score": 0.7,
            },
            {
                "ticker": "DOWN",
                "article_count": 2,
                "sentiment_mean": 0.5,
                "sentiment_pos_share": 0.8,
                "sentiment_neg_share": 0.0,
                "sentiment_score": 0.8,
            },
            {
                "ticker": "THIN",
                "article_count": 2,
                "sentiment_mean": 0.5,
                "sentiment_pos_share": 0.8,
                "sentiment_neg_share": 0.0,
                "sentiment_score": 0.8,
            },
        ]
    )
    ranked = build_ranked_candidates(
        technical,
        sentiment,
        weights={
            "sentiment": 0.22,
            "momentum": 0.18,
            "risk_adjusted_momentum": 0.25,
            "trend": 0.20,
            "volatility_penalty": 0.10,
            "volume_surge": 0.05,
        },
        min_price_usd=5.0,
        max_price_usd=550.0,
        min_avg_dollar_volume=20_000_000,
        require_uptrend=True,
        min_composite_score=0.0,
        weekly_budget_usd=400.0,
    )
    assert list(ranked["ticker"]) == ["GOOD"]
