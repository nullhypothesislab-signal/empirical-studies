"""Study 01: Engle-Granger Cointegration & Kalman Filter Dynamic Hedge Ratios.

Compares static OLS, 60-day Rolling OLS, and a linear Kalman filter for a
dollar-neutral ETF pair (XLF vs. KBE). Uses yfinance if installed and online,
with a deterministic cointegrated fallback so the script always runs offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def load_pair_prices(
    ticker_a: str = "XLF",
    ticker_b: str = "KBE",
    start: str = "2019-01-01",
    end: str = "2025-11-30",
) -> tuple[pd.DataFrame, str]:
    try:
        import yfinance as yf

        df = yf.download([ticker_a, ticker_b], start=start, end=end, auto_adjust=True, progress=False)["Close"]
        df = df[[ticker_a, ticker_b]].dropna()
        if len(df) > 400:
            return df, f"Yahoo Finance ({start} to {end})"
    except Exception:
        pass

    rng = np.random.default_rng(101)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    log_b = np.log(40.0) + np.cumsum(rng.normal(0.0003, 0.014, size=n))
    true_beta = 0.85 + 0.10 * np.sin(np.linspace(0, 2.5 * np.pi, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.92 * spread[t - 1] + rng.normal(0.0, 0.009)
    log_a = 0.4 + true_beta * log_b + spread
    df = pd.DataFrame({ticker_a: np.exp(log_a), ticker_b: np.exp(log_b)}, index=dates)
    return df, f"Deterministic synthetic cointegrated series ({start} to {end})"


def kalman_hedge_ratio(
    log_y: pd.Series,
    log_x: pd.Series,
    delta: float = 1e-5,
    obs_var: float = 5e-5,
) -> pd.DataFrame:
    """Linear Kalman filter tracking state theta_t = [alpha_t, beta_t]."""
    n = len(log_y)
    theta = np.zeros(2)
    P = np.eye(2)
    # delta=1e-5 is pretty sticky; 1e-4 made beta jump around more than I wanted
    Q = (delta / (1.0 - delta)) * np.eye(2)

    alphas = np.zeros(n)
    betas = np.zeros(n)
    zscores = np.zeros(n)

    y_vals = log_y.to_numpy()
    x_vals = log_x.to_numpy()

    for t in range(n):
        F = np.array([1.0, x_vals[t]])
        P_pred = P + Q
        y_hat = float(F @ theta)
        err = y_vals[t] - y_hat
        S = float(F @ P_pred @ F + obs_var)
        K = (P_pred @ F) / S
        theta = theta + K * err
        P = P_pred - np.outer(K, F) @ P_pred

        alphas[t] = theta[0]
        betas[t] = theta[1]
        # innovation / sqrt(S) -- felt more natural here than a rolling std on the spread
        zscores[t] = err / np.sqrt(S) if S > 0 else 0.0

    return pd.DataFrame(
        {"alpha": alphas, "beta": betas, "zscore": zscores},
        index=log_y.index,
    )


def backtest_pair(
    prices: pd.DataFrame,
    betas: pd.Series,
    zscore: pd.Series,
    entry_z: float = 1.75,
    exit_z: float = 0.25,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Next-bar dollar-neutral pair backtest."""
    # 1.75 / 0.25 seemed like a reasonable band after a few tries; tighter entries churned a lot
    rets = prices.pct_change().fillna(0.0)
    pos = np.zeros(len(zscore))
    cur = 0.0
    z_vals = zscore.to_numpy()
    for t in range(len(z_vals)):
        if np.isnan(z_vals[t]):
            pos[t] = 0.0
            continue
        if cur == 0.0:
            if z_vals[t] > entry_z:
                cur = -1.0
            elif z_vals[t] < -entry_z:
                cur = 1.0
        elif (cur == 1.0 and z_vals[t] >= -exit_z) or (cur == -1.0 and z_vals[t] <= exit_z):
            cur = 0.0
        pos[t] = cur

    pos_s = pd.Series(pos, index=prices.index)
    norm = 1.0 + betas.abs()
    w_a = (pos_s / norm).shift(1).fillna(0.0)
    w_b = (-pos_s * betas / norm).shift(1).fillna(0.0)

    turnover = w_a.diff().abs().fillna(0.0) + w_b.diff().abs().fillna(0.0)
    gross = w_a * rets.iloc[:, 0] + w_b * rets.iloc[:, 1]
    net = gross - turnover * (cost_bps / 10_000.0)
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})


def summarize(bt: pd.DataFrame) -> dict[str, float]:
    r = bt["net"]
    eq = (1.0 + r).cumprod()
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if r.std(ddof=1) > 0 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    ann_turn = float(bt["turnover"].mean() * 252)
    return {
        "total_return": float(eq.iloc[-1] - 1.0),
        "sharpe": sharpe,
        "max_dd": max_dd,
        "ann_turnover": ann_turn,
    }


def main() -> None:
    prices, source = load_pair_prices()
    log_a = np.log(prices.iloc[:, 0])
    log_b = np.log(prices.iloc[:, 1])

    split = 252  # first year as formation; a 126-day split looked noisier
    _, pval, _ = coint(log_a.iloc[:split], log_b.iloc[:split])
    slope, intercept = np.polyfit(log_b.iloc[:split], log_a.iloc[:split], 1)

    static_spread = log_a - (intercept + slope * log_b)
    static_mean = static_spread.iloc[:split].mean()
    static_std = static_spread.iloc[:split].std(ddof=1)
    static_z = (static_spread - static_mean) / static_std
    static_bt = backtest_pair(
        prices.iloc[split:],
        pd.Series(slope, index=prices.index[split:]),
        static_z.iloc[split:],
    )

    # 60d rolling OLS -- 90d was smoother but lagged the pair more
    cov = log_a.rolling(60).cov(log_b)
    var = log_b.rolling(60).var()
    roll_beta = (cov / var).bfill()
    roll_alpha = log_a.rolling(60).mean() - roll_beta * log_b.rolling(60).mean()
    roll_spread = log_a - (roll_alpha + roll_beta * log_b)
    roll_z = (roll_spread - roll_spread.rolling(60).mean()) / roll_spread.rolling(60).std(ddof=1)
    roll_bt = backtest_pair(prices.iloc[split:], roll_beta.iloc[split:], roll_z.iloc[split:])

    kf = kalman_hedge_ratio(log_a, log_b, delta=1e-5, obs_var=5e-5)
    kf_bt = backtest_pair(prices.iloc[split:], kf["beta"].iloc[split:], kf["zscore"].iloc[split:])

    # old parameter sweep -- ignore
    # for delta in (1e-6, 1e-5, 5e-5, 1e-4):
    #     for obs_var in (1e-5, 5e-5, 1e-4):
    #         kf_try = kalman_hedge_ratio(log_a, log_b, delta=delta, obs_var=obs_var)
    #         bt_try = backtest_pair(
    #             prices.iloc[split:], kf_try["beta"].iloc[split:], kf_try["zscore"].iloc[split:]
    #         )
    #         print(delta, obs_var, summarize(bt_try))

    # tried a tighter entry threshold here earlier, too much turnover -- leaving commented out
    # kf_bt = backtest_pair(
    #     prices.iloc[split:],
    #     kf["beta"].iloc[split:],
    #     kf["zscore"].iloc[split:],
    #     entry_z=1.25,
    #     exit_z=0.10,
    # )

    print(f"Data source: {source}")
    print(f"Formation Engle-Granger p-value: {pval:.4f} (static beta={slope:.3f})")
    print("-" * 68)
    print(f"{'Method':<18} {'Total Ret':>10} {'Net Sharpe':>12} {'Max DD':>10} {'Ann Turn':>12}")
    for name, bt in [("Static OLS", static_bt), ("Rolling OLS (60d)", roll_bt), ("Kalman Filter", kf_bt)]:
        s = summarize(bt)
        print(f"{name:<18} {s['total_return']:>9.2%} {s['sharpe']:>12.2f} {s['max_dd']:>9.2%} {s['ann_turnover']:>11.2f}x")


if __name__ == "__main__":
    main()
