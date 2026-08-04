from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    budget_hkd: float
    max_positions: int
    min_price_usd: float
    max_price_usd: float
    lookback_days: int
    news_lookback_days: int
    min_avg_dollar_volume: float
    weights: dict[str, float]
    universe: list[str]
    news_rss_url: str
    raw_dir: Path
    processed_dir: Path
    output_dir: Path

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)

        paths = raw.get("paths", {})
        return cls(
            budget_hkd=float(raw["budget_hkd"]),
            max_positions=int(raw["max_positions"]),
            min_price_usd=float(raw["min_price_usd"]),
            max_price_usd=float(raw["max_price_usd"]),
            lookback_days=int(raw["lookback_days"]),
            news_lookback_days=int(raw["news_lookback_days"]),
            min_avg_dollar_volume=float(raw["min_avg_dollar_volume"]),
            weights=dict(raw["weights"]),
            universe=[str(t).upper() for t in raw["universe"]],
            news_rss_url=str(raw["news_rss_url"]),
            raw_dir=Path(paths.get("raw_dir", "data/raw")),
            processed_dir=Path(paths.get("processed_dir", "data/processed")),
            output_dir=Path(paths.get("output_dir", "outputs")),
        )


def ensure_dirs(cfg: PipelineConfig) -> None:
    for d in (cfg.raw_dir, cfg.processed_dir, cfg.output_dir):
        d.mkdir(parents=True, exist_ok=True)
