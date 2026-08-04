# Weekly US Stock Sentiment Pipeline

Predict which US stocks to buy each week for a **HK$5,000** investment using news sentiment and exchange market data.

## What it does

1. **Ingest** – Downloads OHLCV for a liquid US stock universe (Yahoo Finance) and weekly headlines (Yahoo Finance RSS).
2. **Features** – Builds momentum / trend / volatility / volume signals and VADER news sentiment per ticker.
3. **Score** – Ranks names with a weighted composite score (configurable in `config.yaml`).
4. **Allocate** – Converts the top ranks into whole-share buys that fit ~HK$5,000 (FX-adjusted via live USD/HKD).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the weekly pipeline
python scripts/run_weekly.py
# or
python -m pipeline.run
```

Outputs land in `outputs/`:

| File | Contents |
|------|----------|
| `weekly_picks_*.csv` | Recommended tickers, shares, HKD cost |
| `weekly_report_*.md` | Human-readable report |
| `weekly_summary_*.json` | Machine-readable summary |

## Configuration

Edit `config.yaml`:

- `budget_hkd` – default `5000`
- `max_positions` – diversification cap (default `5`)
- `universe` – tickers to scan
- `weights` – sentiment vs technical blend

## Tests

```bash
PYTHONPATH=src pytest -q
```

## Disclaimer

This is a research / education pipeline, **not financial advice**. Markets are risky; size and timing decisions are yours.
