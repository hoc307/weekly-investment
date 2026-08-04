from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import pandas as pd


def fetch_news_for_universe(
    tickers: list[str],
    rss_url_template: str,
    lookback_days: int = 7,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Pull recent headlines per ticker from Yahoo Finance RSS."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    rows: list[dict] = []

    for ticker in tickers:
        url = rss_url_template.format(ticker=ticker)
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue

        for entry in feed.entries:
            published = _parse_published(entry)
            if published is None or published < cutoff:
                continue
            title = (entry.get("title") or "").strip()
            summary = (entry.get("summary") or entry.get("description") or "").strip()
            if not title:
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "title": title,
                    "summary": summary,
                    "published_at": published.replace(tzinfo=None),
                    "link": entry.get("link", ""),
                    "source": "yahoo_rss",
                }
            )

    out = pd.DataFrame(
        rows,
        columns=["ticker", "title", "summary", "published_at", "link", "source"],
    )
    if not out.empty:
        out = out.sort_values(["ticker", "published_at"], ascending=[True, False])
        out = out.drop_duplicates(subset=["ticker", "title"]).reset_index(drop=True)

    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        out.to_csv(raw_dir / f"news_{stamp}.csv", index=False)

    return out


def _parse_published(entry: dict) -> datetime | None:
    if getattr(entry, "published_parsed", None):
        try:
            return datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        except Exception:
            pass
    published = entry.get("published")
    if published:
        try:
            dt = parsedate_to_datetime(published)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None
    return None
