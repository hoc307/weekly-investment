# weekly-investment

Optimized US-stock buyer for a **HK$10,000 / month** budget using news sentiment + exchange data.

## Strategy (RASM)

**Risk-Adjusted Sentiment Momentum** with monthly deploy (default):

- Score: risk-adj momentum + VADER news + trend/vol filters  
- Risk: sector cap (2), name cap (35%), uptrend + quality floor  
- Execution: whole shares + leftover sweep for capital efficiency  

See [STRATEGY.md](STRATEGY.md) for full design.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_weekly.py
```

## Config highlights (`config.yaml`)

- `monthly_budget_hkd: 10000`
- `deploy_mode: monthly` (or `weekly` for 4× DCA)
- scoring weights, universe, sector map, backtest window

## Outputs

`outputs/weekly_picks_*.csv`, `weekly_report_*.md`, `weekly_summary_*.json`, equity curve.

## Disclaimer

Research tooling only — **not financial advice**.
