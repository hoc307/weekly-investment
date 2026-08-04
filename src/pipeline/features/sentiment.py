from __future__ import annotations

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def score_news_sentiment(news: pd.DataFrame) -> pd.DataFrame:
    """
    Score headlines with VADER and aggregate to ticker-level sentiment features.
    """
    analyzer = SentimentIntensityAnalyzer()

    if news.empty:
        return pd.DataFrame(
            columns=[
                "ticker",
                "article_count",
                "sentiment_mean",
                "sentiment_pos_share",
                "sentiment_neg_share",
                "sentiment_score",
            ]
        )

    scored = news.copy()
    compounds: list[float] = []
    for _, row in scored.iterrows():
        text = f"{row.get('title', '')}. {row.get('summary', '')}".strip()
        compounds.append(float(analyzer.polarity_scores(text)["compound"]))
    scored["compound"] = compounds

    rows: list[dict] = []
    for ticker, g in scored.groupby("ticker"):
        mean = float(g["compound"].mean())
        pos_share = float((g["compound"] > 0.05).mean())
        neg_share = float((g["compound"] < -0.05).mean())
        # Map mean compound [-1,1] plus positivity tilt into [0,1]
        sentiment_score = _clamp01(0.5 + 0.4 * mean + 0.1 * (pos_share - neg_share))
        rows.append(
            {
                "ticker": ticker,
                "article_count": int(len(g)),
                "sentiment_mean": mean,
                "sentiment_pos_share": pos_share,
                "sentiment_neg_share": neg_share,
                "sentiment_score": sentiment_score,
            }
        )

    return pd.DataFrame(rows)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))
