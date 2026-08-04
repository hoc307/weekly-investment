from __future__ import annotations

import math

import pandas as pd


def allocate_budget(
    ranked: pd.DataFrame,
    budget_hkd: float,
    usd_hkd: float,
    max_positions: int,
) -> pd.DataFrame:
    """
    Convert top-ranked names into whole-share buys within a weekly HKD budget.

    Allocation uses score-weighted dollars, then floors to whole shares so the
    total spend never exceeds the USD equivalent of the HKD budget.
    """
    if ranked.empty:
        return pd.DataFrame()

    budget_usd = budget_hkd / usd_hkd
    top = ranked.head(max_positions).copy()
    # Softmax-ish weights on composite score for diversification
    scores = top["composite_score"].clip(lower=1e-6)
    weights = scores / scores.sum()

    allocations: list[dict] = []
    remaining_usd = budget_usd

    # First pass: target dollars by weight
    targets = (weights * budget_usd).tolist()
    for i, (_, row) in enumerate(top.iterrows()):
        price = float(row["price_usd"])
        if price <= 0:
            continue
        target = targets[i]
        shares = math.floor(min(target, remaining_usd) / price)
        # Ensure at least 1 share for the #1 pick if affordable
        if i == 0 and shares == 0 and price <= remaining_usd:
            shares = 1
        cost_usd = shares * price
        remaining_usd -= cost_usd
        allocations.append(
            {
                "rank": int(row["rank"]),
                "ticker": row["ticker"],
                "price_usd": round(price, 4),
                "shares": int(shares),
                "cost_usd": round(cost_usd, 2),
                "cost_hkd": round(cost_usd * usd_hkd, 2),
                "weight": round(float(weights.iloc[i]), 4),
                "composite_score": round(float(row["composite_score"]), 4),
                "sentiment_score": round(float(row["sentiment_score"]), 4),
                "momentum_score": round(float(row["momentum_score"]), 4),
                "article_count": int(row["article_count"]),
                "rationale": _rationale(row),
            }
        )

    # Second pass: spend leftover on highest-ranked affordable names
    if remaining_usd > 0 and allocations:
        for alloc in allocations:
            price = alloc["price_usd"]
            if price <= 0:
                continue
            extra = math.floor(remaining_usd / price)
            if extra <= 0:
                continue
            alloc["shares"] += extra
            add_usd = extra * price
            alloc["cost_usd"] = round(alloc["cost_usd"] + add_usd, 2)
            alloc["cost_hkd"] = round(alloc["cost_usd"] * usd_hkd, 2)
            remaining_usd -= add_usd
            if remaining_usd < min(a["price_usd"] for a in allocations):
                break

    out = pd.DataFrame(allocations)
    if not out.empty:
        out = out[out["shares"] > 0].reset_index(drop=True)
    return out


def _rationale(row: pd.Series) -> str:
    bits: list[str] = []
    sent = float(row["sentiment_score"])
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

    if float(row.get("trend_score", 0)) >= 0.75:
        bits.append("uptrend vs MAs")

    if int(row.get("article_count", 0)) == 0:
        bits.append("no recent headlines (neutral prior)")

    return "; ".join(bits)
