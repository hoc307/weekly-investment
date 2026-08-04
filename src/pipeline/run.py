from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tabulate import tabulate

# Allow `python -m pipeline.run` from src/
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pipeline.allocate.portfolio import allocate_budget
from pipeline.config import PipelineConfig, ensure_dirs
from pipeline.features.sentiment import score_news_sentiment
from pipeline.features.technical import build_technical_features
from pipeline.ingest.news import fetch_news_for_universe
from pipeline.ingest.prices import fetch_price_history, fetch_usd_hkd_rate
from pipeline.model.scorer import build_ranked_candidates


def run_pipeline(config_path: str | Path = "config.yaml") -> dict:
    cfg = PipelineConfig.from_yaml(config_path)
    ensure_dirs(cfg)

    as_of = datetime.now(timezone.utc)
    stamp = as_of.strftime("%Y%m%d_%H%M%S")

    print("==> Fetching USD/HKD rate")
    usd_hkd = fetch_usd_hkd_rate()
    budget_usd = cfg.budget_hkd / usd_hkd
    print(f"    USD/HKD={usd_hkd:.4f}  |  budget={cfg.budget_hkd:.0f} HKD (~{budget_usd:.2f} USD)")

    print(f"==> Downloading prices for {len(cfg.universe)} tickers")
    prices = fetch_price_history(cfg.universe, cfg.lookback_days, cfg.raw_dir)
    print(f"    rows={len(prices)}  tickers={prices['ticker'].nunique()}")

    print("==> Fetching news headlines")
    news = fetch_news_for_universe(
        cfg.universe,
        cfg.news_rss_url,
        cfg.news_lookback_days,
        cfg.raw_dir,
    )
    print(f"    headlines={len(news)}  tickers_with_news={news['ticker'].nunique() if not news.empty else 0}")

    print("==> Building technical + sentiment features")
    technical = build_technical_features(prices)
    sentiment = score_news_sentiment(news)

    print("==> Scoring and ranking candidates")
    ranked = build_ranked_candidates(
        technical,
        sentiment,
        cfg.weights,
        cfg.min_price_usd,
        cfg.max_price_usd,
        cfg.min_avg_dollar_volume,
    )

    print("==> Allocating weekly budget")
    picks = allocate_budget(ranked, cfg.budget_hkd, usd_hkd, cfg.max_positions)

    # Persist artifacts
    ranked_path = cfg.processed_dir / f"ranked_{stamp}.csv"
    picks_path = cfg.output_dir / f"weekly_picks_{stamp}.csv"
    report_path = cfg.output_dir / f"weekly_report_{stamp}.md"
    summary_path = cfg.output_dir / f"weekly_summary_{stamp}.json"

    ranked.to_csv(ranked_path, index=False)
    picks.to_csv(picks_path, index=False)

    report = _render_report(as_of, cfg, usd_hkd, ranked, picks, news)
    report_path.write_text(report, encoding="utf-8")

    summary = {
        "as_of_utc": as_of.isoformat(),
        "budget_hkd": cfg.budget_hkd,
        "usd_hkd": usd_hkd,
        "budget_usd": round(budget_usd, 2),
        "universe_size": len(cfg.universe),
        "candidates_scored": int(len(ranked)),
        "headlines": int(len(news)),
        "total_cost_hkd": round(float(picks["cost_hkd"].sum()), 2) if not picks.empty else 0.0,
        "total_cost_usd": round(float(picks["cost_usd"].sum()), 2) if not picks.empty else 0.0,
        "picks": picks.to_dict(orient="records") if not picks.empty else [],
        "artifacts": {
            "ranked_csv": str(ranked_path),
            "picks_csv": str(picks_path),
            "report_md": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_console(picks, usd_hkd, cfg.budget_hkd)
    print(f"\nArtifacts:\n  {picks_path}\n  {report_path}\n  {summary_path}")
    return summary


def _render_report(
    as_of: datetime,
    cfg: PipelineConfig,
    usd_hkd: float,
    ranked: pd.DataFrame,
    picks: pd.DataFrame,
    news: pd.DataFrame,
) -> str:
    lines = [
        "# Weekly US Stock Recommendation",
        "",
        f"- Generated (UTC): `{as_of.strftime('%Y-%m-%d %H:%M')}`",
        f"- Budget: **{cfg.budget_hkd:.0f} HKD** (~{cfg.budget_hkd / usd_hkd:.2f} USD @ {usd_hkd:.4f})",
        f"- Universe size: {len(cfg.universe)}",
        f"- Candidates after filters: {len(ranked)}",
        f"- Headlines ingested: {len(news)}",
        "",
        "## Recommended buys",
        "",
    ]
    if picks.empty:
        lines.append("_No affordable positions found within budget/filters._")
    else:
        show = picks[
            [
                "rank",
                "ticker",
                "shares",
                "price_usd",
                "cost_usd",
                "cost_hkd",
                "composite_score",
                "sentiment_score",
                "rationale",
            ]
        ]
        lines.append(tabulate(show, headers="keys", tablefmt="github", showindex=False))
        lines.append("")
        lines.append(
            f"**Total spend:** {picks['cost_hkd'].sum():.2f} HKD "
            f"({picks['cost_usd'].sum():.2f} USD) — leftover "
            f"{cfg.budget_hkd - picks['cost_hkd'].sum():.2f} HKD"
        )

    lines.extend(["", "## Top 10 scored universe", ""])
    if ranked.empty:
        lines.append("_No candidates._")
    else:
        top = ranked.head(10)[
            [
                "rank",
                "ticker",
                "price_usd",
                "composite_score",
                "sentiment_score",
                "momentum_score",
                "article_count",
                "ret_1w",
                "ret_1m",
            ]
        ].copy()
        for c in ("composite_score", "sentiment_score", "momentum_score", "ret_1w", "ret_1m"):
            top[c] = top[c].map(lambda x: round(float(x), 4))
        top["price_usd"] = top["price_usd"].map(lambda x: round(float(x), 2))
        lines.append(tabulate(top, headers="keys", tablefmt="github", showindex=False))

    lines.extend(
        [
            "",
            "## Method (short)",
            "",
            "1. Pull 90d OHLCV via Yahoo Finance and weekly headlines via Yahoo RSS.",
            "2. Score news with VADER sentiment; build momentum/trend/vol/volume features.",
            "3. Rank by weighted composite score; allocate whole shares within the HKD budget.",
            "",
            "> Not financial advice. Past signals do not guarantee future returns.",
            "",
        ]
    )
    return "\n".join(lines)


def _print_console(picks: pd.DataFrame, usd_hkd: float, budget_hkd: float) -> None:
    print("\n========== WEEKLY PICKS ==========")
    if picks.empty:
        print("No picks.")
        return
    print(
        tabulate(
            picks[["ticker", "shares", "price_usd", "cost_hkd", "composite_score", "rationale"]],
            headers="keys",
            tablefmt="simple",
            showindex=False,
        )
    )
    spent = float(picks["cost_hkd"].sum())
    print(f"\nSpent {spent:.2f} / {budget_hkd:.0f} HKD  (USD/HKD {usd_hkd:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Weekly US stock picks from news sentiment + market data"
    )
    parser.add_argument(
        "-c",
        "--config",
        default=str(ROOT / "config.yaml"),
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
