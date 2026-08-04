from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pipeline.allocate.portfolio import allocate_budget
from pipeline.config import PipelineConfig, ensure_dirs
from pipeline.features.sentiment import score_news_sentiment
from pipeline.features.technical import build_technical_features
from pipeline.ingest.news import fetch_news_for_universe
from pipeline.ingest.prices import fetch_price_history, fetch_usd_hkd_rate
from pipeline.model.backtest import run_backtest
from pipeline.model.scorer import build_ranked_candidates


def run_pipeline(config_path: str | Path = "config.yaml", with_backtest: bool = True) -> dict:
    cfg = PipelineConfig.from_yaml(config_path)
    ensure_dirs(cfg)

    as_of = datetime.now(timezone.utc)
    stamp = as_of.strftime("%Y%m%d_%H%M%S")

    print("==> Strategy: Risk-Adjusted Sentiment Momentum (RASM) + monthly DCA")
    print(
        f"    Monthly budget={cfg.monthly_budget_hkd:.0f} HKD | "
        f"deploy_mode={cfg.deploy_mode} | "
        f"this run budget={cfg.budget_hkd:.0f} HKD"
    )

    print("==> Fetching USD/HKD rate")
    usd_hkd = fetch_usd_hkd_rate()
    deploy_usd = cfg.budget_hkd / usd_hkd
    print(f"    USD/HKD={usd_hkd:.4f}  |  deploy≈{deploy_usd:.2f} USD")

    tickers = list(dict.fromkeys(cfg.universe + [cfg.benchmark]))
    print(f"==> Downloading prices for {len(tickers)} tickers")
    prices = fetch_price_history(tickers, cfg.lookback_days, cfg.raw_dir)
    print(f"    rows={len(prices)}  tickers={prices['ticker'].nunique()}")

    print("==> Fetching news headlines")
    news = fetch_news_for_universe(
        cfg.universe,
        cfg.news_rss_url,
        cfg.news_lookback_days,
        cfg.raw_dir,
    )
    print(
        f"    headlines={len(news)}  "
        f"tickers_with_news={news['ticker'].nunique() if not news.empty else 0}"
    )

    print("==> Building technical + sentiment features")
    technical = build_technical_features(prices[prices["ticker"].isin(cfg.universe)])
    sentiment = score_news_sentiment(news)

    print("==> Scoring and ranking candidates")
    ranked = build_ranked_candidates(
        technical,
        sentiment,
        cfg.weights,
        cfg.min_price_usd,
        cfg.max_price_usd,
        cfg.min_avg_dollar_volume,
        sectors=cfg.sectors,
        require_uptrend=cfg.require_uptrend,
        min_composite_score=cfg.min_composite_score,
        weekly_budget_usd=deploy_usd,
    )

    print(f"==> Allocating {cfg.deploy_mode} budget ({cfg.budget_hkd:.0f} HKD)")
    picks = allocate_budget(
        ranked,
        cfg.budget_hkd,
        usd_hkd,
        cfg.max_positions,
        cfg.max_sector_positions,
        cfg.max_single_position_pct,
        cfg.min_position_pct,
    )

    efficiency = None
    if with_backtest:
        print(f"==> Running {cfg.backtest_weeks}-week efficiency backtest")
        sent_map = {}
        if not sentiment.empty:
            sent_map = dict(zip(sentiment["ticker"], sentiment["sentiment_score"]))
        try:
            # Need longer history for backtest — refetch if needed
            bt_prices = prices
            if cfg.backtest_weeks * 5 > cfg.lookback_days:
                bt_prices = fetch_price_history(
                    tickers, max(cfg.lookback_days, cfg.backtest_weeks * 7 + 90), cfg.raw_dir
                )
            report = run_backtest(bt_prices, cfg, usd_hkd, sent_map)
            efficiency = report.to_dict()
            print(
                f"    return={efficiency['total_return_pct']:.2f}%  "
                f"Sharpe={efficiency['sharpe']:.2f}  "
                f"maxDD={efficiency['max_drawdown_pct']:.2f}%  "
                f"vs {cfg.benchmark} excess={efficiency['excess_return_pct']:.2f}%  "
                f"cap_eff={efficiency['avg_capital_efficiency']:.1%}"
            )
            eq_path = cfg.output_dir / f"equity_curve_{stamp}.csv"
            report.equity_curve_hkd.rename("equity_hkd").to_csv(eq_path, header=True)
        except Exception as exc:
            print(f"    Backtest skipped: {exc}")

    ranked_path = cfg.processed_dir / f"ranked_{stamp}.csv"
    picks_path = cfg.output_dir / f"weekly_picks_{stamp}.csv"
    report_path = cfg.output_dir / f"weekly_report_{stamp}.md"
    summary_path = cfg.output_dir / f"weekly_summary_{stamp}.json"

    ranked.to_csv(ranked_path, index=False)
    picks.to_csv(picks_path, index=False)

    md = _render_report(as_of, cfg, usd_hkd, ranked, picks, news, efficiency)
    report_path.write_text(md, encoding="utf-8")

    summary = {
        "strategy": "RASM_monthly_DCA",
        "as_of_utc": as_of.isoformat(),
        "monthly_budget_hkd": cfg.monthly_budget_hkd,
        "weekly_budget_hkd": cfg.weekly_budget_hkd,
        "deploy_mode": cfg.deploy_mode,
        "budget_hkd": cfg.budget_hkd,
        "usd_hkd": usd_hkd,
        "budget_usd": round(deploy_usd, 2),
        "universe_size": len(cfg.universe),
        "candidates_scored": int(len(ranked)),
        "headlines": int(len(news)),
        "total_cost_hkd": round(float(picks["cost_hkd"].sum()), 2) if not picks.empty else 0.0,
        "total_cost_usd": round(float(picks["cost_usd"].sum()), 2) if not picks.empty else 0.0,
        "capital_efficiency": round(
            float(picks["cost_hkd"].sum() / cfg.budget_hkd), 4
        )
        if not picks.empty and cfg.budget_hkd
        else 0.0,
        "picks": picks.to_dict(orient="records") if not picks.empty else [],
        "efficiency": efficiency,
        "artifacts": {
            "ranked_csv": str(ranked_path),
            "picks_csv": str(picks_path),
            "report_md": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_console(picks, usd_hkd, cfg)
    if efficiency:
        print("\n========== EFFICIENCY (backtest) ==========")
        print(
            tabulate(
                [(k, v) for k, v in efficiency.items()],
                headers=["metric", "value"],
                tablefmt="simple",
            )
        )
    print(f"\nArtifacts:\n  {picks_path}\n  {report_path}\n  {summary_path}")
    return summary


def _render_report(
    as_of: datetime,
    cfg: PipelineConfig,
    usd_hkd: float,
    ranked: pd.DataFrame,
    picks: pd.DataFrame,
    news: pd.DataFrame,
    efficiency: dict | None,
) -> str:
    lines = [
        "# Weekly Investment Plan — RASM Strategy",
        "",
        f"- Generated (UTC): `{as_of.strftime('%Y-%m-%d %H:%M')}`",
        f"- Monthly budget: **{cfg.monthly_budget_hkd:.0f} HKD** (`deploy_mode={cfg.deploy_mode}`)",
        f"- This run deploy: **{cfg.budget_hkd:.0f} HKD** "
        f"(~{cfg.budget_hkd / usd_hkd:.2f} USD @ {usd_hkd:.4f})",
        f"- Universe: {len(cfg.universe)} | Candidates: {len(ranked)} | Headlines: {len(news)}",
        "",
        "## Recommended buys",
        "",
    ]
    if picks.empty:
        lines.append("_No positions passed quality/affordability filters — keep cash._")
    else:
        cols = [
            c
            for c in [
                "rank",
                "ticker",
                "sector",
                "shares",
                "price_usd",
                "cost_hkd",
                "composite_score",
                "ram_score",
                "sentiment_score",
                "rationale",
            ]
            if c in picks.columns
        ]
        lines.append(tabulate(picks[cols], headers="keys", tablefmt="github", showindex=False))
        spent = float(picks["cost_hkd"].sum())
        lines.append("")
        lines.append(
            f"**Spend:** {spent:.2f} / {cfg.budget_hkd:.0f} HKD "
            f"(efficiency {spent / cfg.budget_hkd:.1%})"
        )

    if efficiency:
        lines.extend(
            [
                "",
                "## Strategy efficiency (walk-forward backtest)",
                "",
                f"| Metric | Value |",
                f"|--------|-------|",
                f"| Window | {efficiency['weeks']} weeks |",
                f"| Total invested | {efficiency['total_invested_hkd']:.0f} HKD |",
                f"| Ending value | {efficiency['ending_value_hkd']:.0f} HKD |",
                f"| Total return | {efficiency['total_return_pct']:.2f}% |",
                f"| Annualized return | {efficiency['annualized_return_pct']:.2f}% |",
                f"| Annualized volatility | {efficiency['annualized_vol_pct']:.2f}% |",
                f"| Sharpe | {efficiency['sharpe']:.3f} |",
                f"| Max drawdown | {efficiency['max_drawdown_pct']:.2f}% |",
                f"| Weekly hit rate | {efficiency['hit_rate_pct']:.1f}% |",
                f"| Avg capital efficiency | {efficiency['avg_capital_efficiency']:.1%} |",
                f"| Benchmark ({cfg.benchmark}) DCA return | {efficiency['benchmark_return_pct']:.2f}% |",
                f"| Excess vs benchmark | {efficiency['excess_return_pct']:.2f}% |",
                "",
                "_Backtest uses technical signals historically; live sentiment is applied on the current week only._",
            ]
        )

    lines.extend(["", "## Top ranked names", ""])
    if ranked.empty:
        lines.append("_No candidates._")
    else:
        top = ranked.head(10).copy()
        keep = [
            c
            for c in [
                "rank",
                "ticker",
                "sector",
                "price_usd",
                "composite_score",
                "ram_score",
                "sentiment_score",
                "article_count",
                "ret_1w",
            ]
            if c in top.columns
        ]
        for c in keep:
            if c in ("ticker", "sector"):
                continue
            if c == "article_count" or c == "rank":
                top[c] = top[c].astype(int)
            else:
                top[c] = top[c].map(lambda x: round(float(x), 4))
        lines.append(tabulate(top[keep], headers="keys", tablefmt="github", showindex=False))

    lines.extend(
        [
            "",
            "## Why this strategy for HK$10,000 / month",
            "",
            "1. **Monthly HK$10,000 deploy (default)** — enough to diversify 4–5 US names; set `deploy_mode: weekly` for 4× DCA.",
            "2. **Risk-adjusted momentum** — prefers return per unit of volatility, not raw chase.",
            "3. **Trend + quality floor** — skips weak/downtrend names below the score cutoff.",
            "4. **Sector caps + position caps** — stops over-concentration in correlated tech names.",
            "5. **Affordability filter** — only ranks names buyable inside the deploy budget.",
            "6. **Leftover sweep** — maximizes capital efficiency on whole-share constraints.",
            "",
            "> Not financial advice. Past backtests do not guarantee future results.",
            "",
        ]
    )
    return "\n".join(lines)


def _print_console(picks: pd.DataFrame, usd_hkd: float, cfg: PipelineConfig) -> None:
    print("\n========== RECOMMENDED BUYS ==========")
    print(
        f"Monthly plan: {cfg.monthly_budget_hkd:.0f} HKD  |  "
        f"mode={cfg.deploy_mode}  |  deploy: {cfg.budget_hkd:.0f} HKD"
    )
    if picks.empty:
        print("No picks — hold cash.")
        return
    cols = [
        c
        for c in [
            "ticker",
            "sector",
            "shares",
            "price_usd",
            "cost_hkd",
            "composite_score",
            "rationale",
        ]
        if c in picks.columns
    ]
    print(tabulate(picks[cols], headers="keys", tablefmt="simple", showindex=False))
    spent = float(picks["cost_hkd"].sum())
    print(
        f"\nSpent {spent:.2f} / {cfg.budget_hkd:.0f} HKD "
        f"({spent / cfg.budget_hkd:.1%} efficient)  FX={usd_hkd:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimized weekly US stock picks for a monthly HKD budget"
    )
    parser.add_argument("-c", "--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--no-backtest", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.config, with_backtest=not args.no_backtest)


if __name__ == "__main__":
    main()
