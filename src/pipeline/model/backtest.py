from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.allocate.portfolio import allocate_budget
from pipeline.features.technical import build_technical_features
from pipeline.model.scorer import build_ranked_candidates


@dataclass
class EfficiencyReport:
    weeks: int
    monthly_budget_hkd: float
    total_invested_hkd: float
    ending_value_hkd: float
    total_return_pct: float
    annualized_return_pct: float
    annualized_vol_pct: float
    sharpe: float
    max_drawdown_pct: float
    hit_rate_pct: float
    avg_capital_efficiency: float
    benchmark_return_pct: float
    excess_return_pct: float
    weekly_returns: pd.Series
    equity_curve_hkd: pd.Series

    def to_dict(self) -> dict:
        return {
            "weeks": self.weeks,
            "monthly_budget_hkd": self.monthly_budget_hkd,
            "total_invested_hkd": round(self.total_invested_hkd, 2),
            "ending_value_hkd": round(self.ending_value_hkd, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "annualized_return_pct": round(self.annualized_return_pct, 2),
            "annualized_vol_pct": round(self.annualized_vol_pct, 2),
            "sharpe": round(self.sharpe, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "hit_rate_pct": round(self.hit_rate_pct, 2),
            "avg_capital_efficiency": round(self.avg_capital_efficiency, 4),
            "benchmark_return_pct": round(self.benchmark_return_pct, 2),
            "excess_return_pct": round(self.excess_return_pct, 2),
        }


def run_backtest(
    prices: pd.DataFrame,
    cfg,
    usd_hkd: float,
    sentiment_by_ticker: dict[str, float] | None = None,
) -> EfficiencyReport:
    """
    Walk-forward weekly DCA paper trade with time-weighted weekly returns.

    Each week: add tranche → buy at as-of prices → hold to next week → measure TWR.
    Total return = ending portfolio / cumulative capital contributed − 1.
    """
    sentiment_by_ticker = sentiment_by_ticker or {}
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    all_dates = sorted(prices["date"].dropna().unique())
    if len(all_dates) < 60:
        raise RuntimeError("Need more price history for backtest")

    date_df = pd.DataFrame({"date": all_dates})
    date_df["week"] = date_df["date"].dt.isocalendar().week.astype(int)
    date_df["year"] = date_df["date"].dt.isocalendar().year.astype(int)
    week_ends = date_df.groupby(["year", "week"], sort=True)["date"].max().tolist()

    warmup = pd.Timestamp(all_dates[0]) + pd.Timedelta(
        days=max(60, min(cfg.lookback_days // 3, 120))
    )
    week_ends = [d for d in week_ends if pd.Timestamp(d) >= warmup]
    week_ends = week_ends[-(cfg.backtest_weeks + 1) :]
    if len(week_ends) < 8:
        raise RuntimeError("Insufficient weekly bars after warmup")

    cash_hkd = 0.0
    holdings: dict[str, float] = {}
    invested_hkd = 0.0
    efficiencies: list[float] = []
    equity_points: list[tuple[pd.Timestamp, float]] = []
    perf_returns: list[float] = []

    cost_rate = cfg.transaction_cost_bps / 10_000.0
    # Match live deploy mode: monthly lump every 4 weeks, or weekly DCA
    if getattr(cfg, "deploy_mode", "monthly") == "weekly":
        contribution_hkd = cfg.weekly_budget_hkd
        contribute_every = 1
    else:
        contribution_hkd = cfg.monthly_budget_hkd
        contribute_every = max(cfg.weeks_per_month, 1)
    deploy_budget_usd = contribution_hkd / usd_hkd

    base_sentiment = pd.DataFrame(
        [
            {
                "ticker": t,
                "article_count": 0,
                "sentiment_mean": 0.0,
                "sentiment_pos_share": 0.0,
                "sentiment_neg_share": 0.0,
                "sentiment_score": float(sentiment_by_ticker.get(t, 0.5)),
            }
            for t in cfg.universe
        ]
    )

    close_panel = (
        prices.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
        .sort_index()
        .ffill()
    )

    for i in range(len(week_ends) - 1):
        as_of = pd.Timestamp(week_ends[i])
        next_as_of = pd.Timestamp(week_ends[i + 1])

        technical = build_technical_features(prices, as_of=as_of)
        ranked = build_ranked_candidates(
            technical,
            base_sentiment,
            cfg.weights,
            cfg.min_price_usd,
            cfg.max_price_usd,
            cfg.min_avg_dollar_volume,
            sectors=cfg.sectors,
            require_uptrend=cfg.require_uptrend,
            min_composite_score=cfg.min_composite_score,
            weekly_budget_usd=deploy_budget_usd,
        )

        # Only deploy capital on contribution weeks (monthly or weekly)
        is_contribute = i % contribute_every == 0
        trade_budget = contribution_hkd if is_contribute else 0.0

        picks = allocate_budget(
            ranked,
            trade_budget,
            usd_hkd,
            cfg.max_positions,
            cfg.max_sector_positions,
            cfg.max_single_position_pct,
            cfg.min_position_pct,
        )

        if is_contribute:
            cash_hkd += contribution_hkd
            invested_hkd += contribution_hkd

        spent = 0.0
        if is_contribute and not picks.empty:
            for _, p in picks.iterrows():
                cost = float(p["cost_hkd"]) * (1.0 + cost_rate)
                if cost > cash_hkd + 1e-9:
                    continue
                cash_hkd -= cost
                spent += float(p["cost_hkd"])
                holdings[p["ticker"]] = holdings.get(p["ticker"], 0.0) + float(p["shares"])
        if is_contribute:
            efficiencies.append(float(spent / contribution_hkd) if contribution_hkd else 0.0)

        value_start = cash_hkd + _holdings_value_hkd(holdings, close_panel, as_of, usd_hkd)
        value_end = cash_hkd + _holdings_value_hkd(holdings, close_panel, next_as_of, usd_hkd)

        if value_start > 1e-6:
            perf_returns.append(value_end / value_start - 1.0)

        equity_points.append((next_as_of, value_end))

    if not equity_points:
        raise RuntimeError("Backtest produced no equity points")

    eq = pd.Series({d: v for d, v in equity_points}).sort_index()
    rets = pd.Series(perf_returns)

    ending = float(eq.iloc[-1])
    total_return = ending / invested_hkd - 1.0 if invested_hkd else 0.0

    years = max((len(week_ends) - 1) / 52.0, 1e-6)
    if len(rets) > 0:
        twr_index = float(np.prod(1.0 + rets.to_numpy()))
        ann_ret = twr_index ** (1 / years) - 1.0 if twr_index > 0 else 0.0
    else:
        ann_ret = 0.0

    if len(rets) > 1 and float(rets.std()) > 1e-12:
        ann_vol = float(rets.std() * np.sqrt(52))
        sharpe = float((rets.mean() * 52) / (rets.std() * np.sqrt(52)))
    else:
        ann_vol, sharpe = 0.0, 0.0

    if len(rets) > 0:
        idx = (1.0 + rets).cumprod()
        max_dd = _max_drawdown(idx)
        hit = float((rets > 0).mean() * 100)
    else:
        max_dd, hit = 0.0, 0.0

    bench_ret = _benchmark_dca_return(
        close_panel,
        cfg.benchmark,
        week_ends,
        contribution_hkd,
        usd_hkd,
        contribute_every,
    )

    return EfficiencyReport(
        weeks=len(week_ends) - 1,
        monthly_budget_hkd=cfg.monthly_budget_hkd,
        total_invested_hkd=invested_hkd,
        ending_value_hkd=ending,
        total_return_pct=total_return * 100,
        annualized_return_pct=float(ann_ret) * 100,
        annualized_vol_pct=ann_vol * 100,
        sharpe=sharpe,
        max_drawdown_pct=max_dd * 100,
        hit_rate_pct=hit,
        avg_capital_efficiency=float(np.mean(efficiencies)) if efficiencies else 0.0,
        benchmark_return_pct=bench_ret * 100,
        excess_return_pct=(total_return - bench_ret) * 100,
        weekly_returns=rets,
        equity_curve_hkd=eq,
    )


def _holdings_value_hkd(
    holdings: dict[str, float],
    close_panel: pd.DataFrame,
    as_of: pd.Timestamp,
    usd_hkd: float,
) -> float:
    if not holdings:
        return 0.0
    available = close_panel.index[close_panel.index <= as_of]
    if len(available) == 0:
        return 0.0
    row = close_panel.loc[available.max()]
    total_usd = 0.0
    for t, sh in holdings.items():
        px = row.get(t, np.nan) if hasattr(row, "get") else row[t] if t in row.index else np.nan
        if pd.notna(px):
            total_usd += float(sh) * float(px)
    return total_usd * usd_hkd


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min()) if len(dd) else 0.0


def _benchmark_dca_return(
    close_panel: pd.DataFrame,
    benchmark: str,
    week_ends: list,
    contribution_hkd: float,
    usd_hkd: float,
    contribute_every: int = 1,
) -> float:
    if benchmark not in close_panel.columns:
        return 0.0

    shares = 0.0
    cash = 0.0
    invested = 0.0

    for i in range(len(week_ends) - 1):
        if i % contribute_every != 0:
            continue
        d = pd.Timestamp(week_ends[i])
        available = close_panel.index[close_panel.index <= d]
        if len(available) == 0:
            continue
        price = float(close_panel.loc[available.max(), benchmark])
        if not np.isfinite(price) or price <= 0:
            continue
        cash += contribution_hkd
        invested += contribution_hkd
        budget_usd = cash / usd_hkd
        bought = int(budget_usd // price)
        if bought > 0:
            cost_hkd = bought * price * usd_hkd
            cash -= cost_hkd
            shares += bought

    last = pd.Timestamp(week_ends[-1])
    available = close_panel.index[close_panel.index <= last]
    if len(available) == 0 or invested <= 0:
        return 0.0
    end_px = float(close_panel.loc[available.max(), benchmark])
    end_val = shares * end_px * usd_hkd + cash
    return end_val / invested - 1.0
