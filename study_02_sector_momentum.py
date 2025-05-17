"""Study 02: Cross-Sectional Sector ETF Momentum (12-1) with Volatility Scaling.

Compares Equal-Weight Long-Only Top-3, Equal-Weight Long-Short (Top-3 / Bottom-3),
and Inverse-Volatility Weighted Long-Short across 10 US Sector ETFs with monthly
rebalancing and 5 bps one-way transaction costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE"]


def load_sector_prices(
    start: str = "2017-01-01",
    end: str = "2025-11-30",
) -> tuple[pd.DataFrame, str]:
    try:
        import yfinance as yf

        df = yf.download(SECTORS, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        df = df[SECTORS].dropna()
        if len(df) > 600:
            return df, f"Yahoo Finance ({start} to {end})"
    except Exception:
        pass

    rng = np.random.default_rng(202)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    mkt = rng.normal(0.00035, 0.0105, size=n)
    betas = np.linspace(0.75, 1.30, len(SECTORS))
    vols = np.linspace(0.006, 0.013, len(SECTORS))

    data = {}
    for i, tkr in enumerate(SECTORS):
        drift_cycle = 0.00025 * np.sin(np.linspace(0, 4 * np.pi, n) + i * 0.7)
        idio = rng.normal(0.0, vols[i], size=n)
        r = betas[i] * mkt + drift_cycle + idio
        data[tkr] = 100.0 * np.cumprod(1.0 + r)
    return pd.DataFrame(data, index=dates), f"Deterministic synthetic sector panel ({start} to {end})"


def build_momentum_weights(
    prices: pd.DataFrame,
    mode: str = "ls_invvol",
    top_k: int = 3,
) -> pd.DataFrame:
    """Monthly 12-1 cross-sectional momentum weights (252d return skipping last 21d)."""
    daily_rets = prices.pct_change()
    # 12-1: skip the last month so this isn't just short-term reversal
    mom_12_1 = prices.shift(21) / prices.shift(252) - 1.0
    # tried 6-1 momentum earlier; ranks flipped more often and turnover jumped -- leaving commented out
    # mom_6_1 = prices.shift(21) / prices.shift(126) - 1.0
    # 60-day vol for the inv-vol weights; 20d was jumpier than I wanted
    vol_60 = daily_rets.rolling(60).std(ddof=1) * np.sqrt(252)

    # month-end stamps from pandas; a few holidays land mid-week, which is fine for this
    month_ends = prices.resample("ME").last().index
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    current_w = pd.Series(0.0, index=prices.columns)

    for dt in prices.index:
        if dt in month_ends and mom_12_1.loc[dt].notna().all() and vol_60.loc[dt].notna().all():
            ranked = mom_12_1.loc[dt].sort_values(ascending=False)
            longs = ranked.index[:top_k]
            shorts = ranked.index[-top_k:]
            w = pd.Series(0.0, index=prices.columns)

            if mode == "long_only_eq":
                w.loc[longs] = 1.0 / top_k
            elif mode == "ls_eq":
                w.loc[longs] = 0.5 / top_k
                w.loc[shorts] = -0.5 / top_k
            elif mode == "ls_invvol":
                # inv-vol on both sides so the book stays roughly dollar-neutral
                inv_l = 1.0 / vol_60.loc[dt, longs]
                inv_s = 1.0 / vol_60.loc[dt, shorts]
                w.loc[longs] = 0.5 * (inv_l / inv_l.sum())
                w.loc[shorts] = -0.5 * (inv_s / inv_s.sum())
            current_w = w
        weights.loc[dt] = current_w

    return weights


def run_strategy(prices: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 5.0) -> dict[str, float]:
    rets = prices.pct_change().fillna(0.0)
    held = weights.shift(1).fillna(0.0)
    active = held.abs().sum(axis=1) > 0
    held, rets = held.loc[active], rets.loc[active]

    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    gross = (held * rets).sum(axis=1)
    net = gross - turnover * (cost_bps / 10_000.0)
    eq = (1.0 + net).cumprod()

    years = len(net) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0)
    ann_vol = float(net.std(ddof=1) * np.sqrt(252))
    sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(252)) if net.std(ddof=1) > 0 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    be_bps = float((gross.sum() / turnover.sum()) * 10_000.0) if turnover.sum() > 0 else 0.0

    return {
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "be_bps": be_bps,
    }


def main() -> None:
    prices, source = load_sector_prices()
    print(f"Data source: {source}")
    print("-" * 74)
    print(f"{'Portfolio':<24} {'CAGR':>8} {'Ann Vol':>9} {'Net Sharpe':>11} {'Max DD':>9} {'BE Cost':>10}")
    # equal-weight first, then inv-vol -- wanted to see if the scaling actually helped
    for label, mode in [
        ("Long-Only Top-3 (Eq)", "long_only_eq"),
        ("Long-Short 3x3 (Eq)", "ls_eq"),
        ("Long-Short 3x3 (InvVol)", "ls_invvol"),
    ]:
        w = build_momentum_weights(prices, mode=mode)
        s = run_strategy(prices, w, cost_bps=5.0)
        print(
            f"{label:<24} {s['cagr']:>7.2%} {s['ann_vol']:>8.2%} "
            f"{s['sharpe']:>11.2f} {s['max_dd']:>8.2%} {s['be_bps']:>8.1f} bps"
        )

    # old parameter sweep -- ignore
    # for k in (2, 3, 4, 5):
    #     w_try = build_momentum_weights(prices, mode="ls_invvol", top_k=k)
    #     print(k, run_strategy(prices, w_try, cost_bps=5.0))


if __name__ == "__main__":
    main()
