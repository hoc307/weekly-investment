from __future__ import annotations

import math

import pandas as pd


def allocate_budget(
    ranked: pd.DataFrame,
    budget_hkd: float,
    usd_hkd: float,
    max_positions: int,
    max_sector_positions: int = 2,
    max_single_position_pct: float = 0.40,
    min_position_pct: float = 0.15,
) -> pd.DataFrame:
    """
    Optimized whole-share allocator for a weekly HKD tranche.

    - Score^1.5 conviction weighting (favor higher-quality names without going 100% concentrated)
    - Sector caps to avoid stacking correlated tech names
    - Per-name max % of tranche
    - Leftover sweep to maximize capital efficiency
    """
    if ranked.empty or budget_hkd <= 0 or usd_hkd <= 0:
        return pd.DataFrame()

    budget_usd = budget_hkd / usd_hkd
    candidates = _apply_sector_cap(ranked, max_positions, max_sector_positions)
    if candidates.empty:
        return pd.DataFrame()

    # Conviction weights: emphasize score without full winner-take-all
    scores = candidates["composite_score"].clip(lower=1e-6) ** 1.5
    weights = scores / scores.sum()

    max_usd = budget_usd * max_single_position_pct
    min_usd = budget_usd * min_position_pct

    allocations: list[dict] = []
    remaining_usd = budget_usd
    targets = (weights * budget_usd).tolist()

    for i, (_, row) in enumerate(candidates.iterrows()):
        price = float(row["price_usd"])
        if price <= 0 or price > remaining_usd:
            continue

        target = min(targets[i], max_usd, remaining_usd)
        shares = math.floor(target / price)

        # Top pick: try to meet minimum meaningful size when affordable
        if i == 0 and shares * price < min_usd and price <= remaining_usd:
            shares = min(math.floor(min(max_usd, remaining_usd) / price), math.floor(remaining_usd / price))

        if shares <= 0 and i == 0 and price <= remaining_usd:
            shares = 1

        if shares <= 0:
            continue

        # Respect max single position after flooring
        while shares > 1 and shares * price > max_usd + 1e-9:
            shares -= 1

        cost_usd = shares * price
        if cost_usd > remaining_usd + 1e-9:
            continue

        remaining_usd -= cost_usd
        allocations.append(
            _row_to_alloc(row, shares, price, cost_usd, usd_hkd, float(weights.iloc[i]))
        )

    # Sweep leftovers into highest-ranked affordable open slots / existing picks
    if remaining_usd > 0:
        remaining_usd = _sweep_leftover(
            allocations, candidates, remaining_usd, usd_hkd, max_usd, budget_usd
        )

    out = pd.DataFrame(allocations)
    if not out.empty:
        out = out[out["shares"] > 0].reset_index(drop=True)
        out["capital_efficiency"] = round(float(out["cost_usd"].sum() / budget_usd), 4)
    return out


def _apply_sector_cap(
    ranked: pd.DataFrame, max_positions: int, max_sector_positions: int
) -> pd.DataFrame:
    selected: list[pd.Series] = []
    sector_counts: dict[str, int] = {}
    for _, row in ranked.iterrows():
        sector = str(row.get("sector", "Other"))
        if sector_counts.get(sector, 0) >= max_sector_positions:
            continue
        selected.append(row)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        if len(selected) >= max_positions:
            break
    if not selected:
        return ranked.head(0)
    return pd.DataFrame(selected).reset_index(drop=True)


def _sweep_leftover(
    allocations: list[dict],
    candidates: pd.DataFrame,
    remaining_usd: float,
    usd_hkd: float,
    max_usd: float,
    budget_usd: float,
) -> float:
    # Prefer topping up existing holdings by rank order
    for alloc in allocations:
        price = alloc["price_usd"]
        if price <= 0:
            continue
        room = max_usd - alloc["cost_usd"]
        if room < price:
            continue
        extra = math.floor(min(remaining_usd, room) / price)
        if extra <= 0:
            continue
        add = extra * price
        alloc["shares"] += extra
        alloc["cost_usd"] = round(alloc["cost_usd"] + add, 2)
        alloc["cost_hkd"] = round(alloc["cost_usd"] * usd_hkd, 2)
        remaining_usd -= add

    # Then open new names if leftover still buys at least 1 share
    held = {a["ticker"] for a in allocations}
    for _, row in candidates.iterrows():
        if remaining_usd <= 0:
            break
        ticker = row["ticker"]
        if ticker in held:
            continue
        price = float(row["price_usd"])
        if price <= 0 or price > remaining_usd or price > max_usd:
            continue
        shares = math.floor(min(remaining_usd, max_usd) / price)
        if shares <= 0:
            continue
        cost_usd = shares * price
        remaining_usd -= cost_usd
        allocations.append(_row_to_alloc(row, shares, price, cost_usd, usd_hkd, 0.0))
        held.add(ticker)
    return remaining_usd


def _row_to_alloc(
    row: pd.Series, shares: int, price: float, cost_usd: float, usd_hkd: float, weight: float
) -> dict:
    return {
        "rank": int(row["rank"]),
        "ticker": row["ticker"],
        "sector": row.get("sector", "Other"),
        "price_usd": round(price, 4),
        "shares": int(shares),
        "cost_usd": round(cost_usd, 2),
        "cost_hkd": round(cost_usd * usd_hkd, 2),
        "weight": round(float(weight), 4),
        "composite_score": round(float(row["composite_score"]), 4),
        "sentiment_score": round(float(row.get("sentiment_score", 0.5)), 4),
        "momentum_score": round(float(row.get("momentum_score", 0.5)), 4),
        "ram_score": round(float(row.get("ram_score", 0.5)), 4),
        "article_count": int(row.get("article_count", 0)),
        "rationale": _rationale(row),
    }


def _rationale(row: pd.Series) -> str:
    bits: list[str] = []
    sent = float(row.get("sentiment_score", 0.5))
    if sent >= 0.6:
        bits.append("bullish news tone")
    elif sent <= 0.4:
        bits.append("cautious news tone")
    else:
        bits.append("neutral news tone")

    if float(row.get("ret_1w", 0)) > 0.02:
        bits.append("positive 1w momentum")
    elif float(row.get("ret_1w", 0)) < -0.02:
        bits.append("weak 1w momentum")

    if float(row.get("risk_adj_momentum", 0)) > 0:
        bits.append("positive risk-adj momentum")

    if float(row.get("trend_score", 0)) >= 0.75:
        bits.append("uptrend vs MAs")

    if int(row.get("article_count", 0)) == 0:
        bits.append("no recent headlines (neutral prior)")

    return "; ".join(bits)
