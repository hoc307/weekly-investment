from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    monthly_budget_hkd: float
    weeks_per_month: int
    weekly_budget_hkd: float
    deploy_mode: str
    max_positions: int
    max_sector_positions: int
    max_single_position_pct: float
    min_position_pct: float
    min_price_usd: float
    max_price_usd: float
    lookback_days: int
    news_lookback_days: int
    min_avg_dollar_volume: float
    require_uptrend: bool
    min_composite_score: float
    weights: dict[str, float]
    sectors: dict[str, str]
    universe: list[str]
    news_rss_url: str
    backtest_weeks: int
    benchmark: str
    transaction_cost_bps: float
    raw_dir: Path
    processed_dir: Path
    output_dir: Path

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)

        paths = raw.get("paths", {})
        bt = raw.get("backtest", {}) or {}
        monthly = float(raw.get("monthly_budget_hkd", raw.get("budget_hkd", 10000)))
        weeks = int(raw.get("weeks_per_month", 4))
        weekly = float(raw.get("weekly_budget_hkd", monthly / max(weeks, 1)))
        deploy_mode = str(raw.get("deploy_mode", "monthly")).lower().strip()

        # Backward compat: old budget_hkd-only configs
        if "monthly_budget_hkd" not in raw and "weekly_budget_hkd" not in raw and "budget_hkd" in raw:
            weekly = float(raw["budget_hkd"])
            monthly = weekly * weeks

        sectors = {str(k).upper(): str(v) for k, v in (raw.get("sectors") or {}).items()}

        return cls(
            monthly_budget_hkd=monthly,
            weeks_per_month=weeks,
            weekly_budget_hkd=weekly,
            deploy_mode=deploy_mode,
            max_positions=int(raw.get("max_positions", 4)),
            max_sector_positions=int(raw.get("max_sector_positions", 2)),
            max_single_position_pct=float(raw.get("max_single_position_pct", 0.4)),
            min_position_pct=float(raw.get("min_position_pct", 0.15)),
            min_price_usd=float(raw.get("min_price_usd", 5.0)),
            max_price_usd=float(raw.get("max_price_usd", 550.0)),
            lookback_days=int(raw.get("lookback_days", 180)),
            news_lookback_days=int(raw.get("news_lookback_days", 7)),
            min_avg_dollar_volume=float(raw.get("min_avg_dollar_volume", 25_000_000)),
            require_uptrend=bool(raw.get("require_uptrend", True)),
            min_composite_score=float(raw.get("min_composite_score", 0.55)),
            weights=dict(raw.get("weights") or {}),
            sectors=sectors,
            universe=[str(t).upper() for t in raw["universe"]],
            news_rss_url=str(raw["news_rss_url"]),
            backtest_weeks=int(bt.get("weeks", 52)),
            benchmark=str(bt.get("benchmark", "SPY")).upper(),
            transaction_cost_bps=float(bt.get("transaction_cost_bps", 5)),
            raw_dir=Path(paths.get("raw_dir", "data/raw")),
            processed_dir=Path(paths.get("processed_dir", "data/processed")),
            output_dir=Path(paths.get("output_dir", "outputs")),
        )

    @property
    def budget_hkd(self) -> float:
        """Active deployment budget for this run (monthly lump or weekly DCA)."""
        if self.deploy_mode == "weekly":
            return self.weekly_budget_hkd
        return self.monthly_budget_hkd



def ensure_dirs(cfg: PipelineConfig) -> None:
    for d in (cfg.raw_dir, cfg.processed_dir, cfg.output_dir):
        d.mkdir(parents=True, exist_ok=True)
