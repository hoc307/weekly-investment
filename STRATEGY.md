# Strategy: Risk-Adjusted Sentiment Momentum (RASM)

## Goal

Deploy **HK$10,000 / month** into US equities using news sentiment + market data, maximizing risk-adjusted return and capital efficiency under whole-share constraints.

## Recommended setup (default)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `deploy_mode` | `monthly` | ~US$1,275 buys 4–5 names; weekly HK$2,500 often collapses to 1 expensive share |
| `max_positions` | 5 | Diversify without over-trading |
| `max_sector_positions` | 2 | Cap correlated tech exposure |
| `max_single_position_pct` | 35% | Avoid single-name blow-up |
| `require_uptrend` | true | Only buy confirmed trends |
| `min_composite_score` | 0.55 | Quality floor — hold cash if nothing clears |

Optional: set `deploy_mode: weekly` for 4× ~HK$2,500 DCA if you prefer lower timing risk over diversification.

## Score blend

1. Risk-adjusted momentum (25%) — return / realized vol  
2. Sentiment / VADER news (22%) — catalyst, not sole driver  
3. Trend vs MAs (20%)  
4. Raw momentum (18%)  
5. Low-vol preference (10%)  
6. Volume surge (5%)  

## Efficiency metrics (auto backtest)

Each run walk-forwards ~52 weeks and reports:

- Total return on invested capital  
- Annualized TWR, volatility, Sharpe  
- Max drawdown & weekly hit rate  
- Average capital efficiency (spend / budget)  
- Excess vs equal SPY DCA  

## How to run

```bash
python scripts/run_weekly.py           # monthly HK$10k deploy + backtest
python scripts/run_weekly.py --no-backtest
```

> Not financial advice. Backtests are historical simulations.
