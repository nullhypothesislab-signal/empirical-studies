"""Study 03: Two-State Gaussian HMM Volatility Regimes with Causal Forward Filtering.

Fits a two-state Gaussian Hidden Markov Model by Baum-Welch / EM to daily SPY
returns and 10-day realized volatility. State probabilities at day t are taken
from the causal forward filter (observations through day t only; no smoother).
Compares unthrottled SPY buy-and-hold with a soft-throttle overlay that scales
exposure down linearly as the filtered high-volatility probability rises.

Uses yfinance if installed and online, with a deterministic regime-switching
fallback so the script always runs offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-12
N_STATES = 2
RV_WINDOW = 10
THROTTLE_SLOPE = 0.70
MIN_EXPOSURE = 1.0 - THROTTLE_SLOPE
COST_BPS = 5.0


@dataclass
class GaussianHMM:
    pi: np.ndarray
    A: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    loglik: float
    n_iter: int


def load_spy_prices(
    start: str = "2016-01-01",
    end: str = "2025-11-30",
) -> tuple[pd.Series, str]:
    try:
        import yfinance as yf

        raw = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close["SPY"] if "SPY" in close.columns else close.iloc[:, 0]
        close = close.dropna().astype(float)
        close.name = "SPY"
        if len(close) > 800:
            return close, f"Yahoo Finance SPY ({start} to {end})"
    except Exception:
        pass

    rng = np.random.default_rng(303)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        if state[t - 1] == 0:
            state[t] = 0 if rng.random() > 0.025 else 1
        else:
            state[t] = 1 if rng.random() > 0.070 else 0
    mu = np.where(state == 0, 0.00048, -0.00040)
    sig = np.where(state == 0, 0.0072, 0.0215)
    rets = rng.normal(mu, sig)
    prices = pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates, name="SPY")
    return prices, f"Deterministic synthetic regime-switching SPY ({start} to {end})"


def build_features(prices: pd.Series) -> pd.DataFrame:
    rets = prices.pct_change()
    rv_10 = rets.rolling(RV_WINDOW).std(ddof=1) * np.sqrt(252.0)
    feat = pd.DataFrame({"ret": rets, "rv_10": rv_10}, index=prices.index).dropna()
    return feat


def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    a = np.asarray(a, dtype=float)
    a_max = np.max(a, axis=axis, keepdims=True)
    summed = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True) + EPS) + a_max
    if axis is None:
        return float(np.squeeze(summed))
    return np.squeeze(summed, axis=axis)


def _normalize_log(log_p: np.ndarray) -> np.ndarray:
    shifted = log_p - _logsumexp(log_p)
    p = np.exp(shifted)
    return p / p.sum()


def emission_loglik(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Diagonal Gaussian log-density for each state. X is (T, D)."""
    t_len, dim = X.shape
    n_states = means.shape[0]
    log_b = np.empty((t_len, n_states))
    for k in range(n_states):
        diff = X - means[k]
        log_b[:, k] = -0.5 * (
            dim * np.log(2.0 * np.pi)
            + np.sum(np.log(variances[k]))
            + np.sum((diff * diff) / variances[k], axis=1)
        )
    return log_b


def stationary_distribution(A: np.ndarray) -> np.ndarray:
    """Stationary distribution of a two-state transition matrix."""
    p01 = float(A[0, 1])
    p10 = float(A[1, 0])
    denom = p01 + p10
    if denom <= EPS:
        return np.array([0.5, 0.5])
    pi_high = p01 / denom
    return np.array([1.0 - pi_high, pi_high])


def _relabel_by_vol(hmm: GaussianHMM) -> GaussianHMM:
    """State 0 = low realized-vol regime, state 1 = high realized-vol regime."""
    order = np.argsort(hmm.means[:, 1])
    if np.array_equal(order, np.arange(N_STATES)):
        return hmm
    return GaussianHMM(
        pi=hmm.pi[order],
        A=hmm.A[np.ix_(order, order)],
        means=hmm.means[order],
        variances=hmm.variances[order],
        loglik=hmm.loglik,
        n_iter=hmm.n_iter,
    )


def fit_baum_welch(
    X: np.ndarray,
    n_iter: int = 100,
    tol: float = 1e-7,
) -> GaussianHMM:
    """Baum-Welch EM for a two-state diagonal Gaussian HMM."""
    t_len, dim = X.shape
    rv = X[:, 1]
    low = rv <= np.median(rv)
    means = np.vstack([X[low].mean(axis=0), X[~low].mean(axis=0)])
    variances = np.vstack(
        [X[low].var(axis=0, ddof=0) + 1e-4, X[~low].var(axis=0, ddof=0) + 1e-4]
    )
    if means[0, 1] > means[1, 1]:
        means = means[::-1].copy()
        variances = variances[::-1].copy()

    pi = np.array([0.80, 0.20])
    A = np.array([[0.96, 0.04], [0.08, 0.92]])
    prev_ll = -np.inf
    loglik = -np.inf
    completed = 0

    for completed in range(1, n_iter + 1):
        log_b = emission_loglik(X, means, variances)
        log_pi = np.log(pi + EPS)
        log_a = np.log(A + EPS)

        log_alpha = np.zeros((t_len, N_STATES))
        log_alpha[0] = log_pi + log_b[0]
        for t in range(1, t_len):
            for j in range(N_STATES):
                log_alpha[t, j] = log_b[t, j] + _logsumexp(log_alpha[t - 1] + log_a[:, j])

        loglik = float(_logsumexp(log_alpha[-1]))

        log_beta = np.zeros((t_len, N_STATES))
        for t in range(t_len - 2, -1, -1):
            for i in range(N_STATES):
                log_beta[t, i] = _logsumexp(log_a[i] + log_b[t + 1] + log_beta[t + 1])

        log_gamma = log_alpha + log_beta
        log_gamma = log_gamma - _logsumexp(log_gamma, axis=1)[:, None]
        gamma = np.exp(log_gamma)

        xi_sum = np.zeros((N_STATES, N_STATES))
        for t in range(t_len - 1):
            log_xi = (
                log_alpha[t][:, None]
                + log_a
                + log_b[t + 1][None, :]
                + log_beta[t + 1][None, :]
            )
            log_xi = log_xi - _logsumexp(log_xi)
            xi_sum += np.exp(log_xi)

        pi = gamma[0] / gamma[0].sum()
        A = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), EPS)
        A = np.clip(A, 1e-6, 1.0)
        A = A / A.sum(axis=1, keepdims=True)

        for k in range(N_STATES):
            w = gamma[:, k]
            wk = float(w.sum()) + EPS
            means[k] = (w[:, None] * X).sum(axis=0) / wk
            diff = X - means[k]
            variances[k] = (w[:, None] * diff * diff).sum(axis=0) / wk
            variances[k] = np.maximum(variances[k], 1e-6)

        if abs(loglik - prev_ll) < tol:
            break
        prev_ll = loglik

    hmm = GaussianHMM(pi=pi, A=A, means=means, variances=variances, loglik=loglik, n_iter=completed)
    hmm = _relabel_by_vol(hmm)
    hmm.pi = stationary_distribution(hmm.A)
    return hmm


def causal_forward_filter(X: np.ndarray, hmm: GaussianHMM) -> np.ndarray:
    """Filtered state probabilities P(S_t | y_1, ..., y_t). No backward pass."""
    log_b = emission_loglik(X, hmm.means, hmm.variances)
    log_pi = np.log(hmm.pi + EPS)
    log_a = np.log(hmm.A + EPS)
    t_len = X.shape[0]
    log_alpha = np.zeros((t_len, N_STATES))
    filtered = np.zeros((t_len, N_STATES))

    log_alpha[0] = log_pi + log_b[0]
    filtered[0] = _normalize_log(log_alpha[0])
    for t in range(1, t_len):
        for j in range(N_STATES):
            log_alpha[t, j] = log_b[t, j] + _logsumexp(log_alpha[t - 1] + log_a[:, j])
        filtered[t] = _normalize_log(log_alpha[t])
    return filtered


def smoothed_posteriors(X: np.ndarray, hmm: GaussianHMM) -> np.ndarray:
    """Forward-backward smoothed P(S_t | y_1, ..., y_T). Diagnostic only."""
    log_b = emission_loglik(X, hmm.means, hmm.variances)
    log_pi = np.log(hmm.pi + EPS)
    log_a = np.log(hmm.A + EPS)
    t_len = X.shape[0]

    log_alpha = np.zeros((t_len, N_STATES))
    log_alpha[0] = log_pi + log_b[0]
    for t in range(1, t_len):
        for j in range(N_STATES):
            log_alpha[t, j] = log_b[t, j] + _logsumexp(log_alpha[t - 1] + log_a[:, j])

    log_beta = np.zeros((t_len, N_STATES))
    for t in range(t_len - 2, -1, -1):
        for i in range(N_STATES):
            log_beta[t, i] = _logsumexp(log_a[i] + log_b[t + 1] + log_beta[t + 1])

    log_gamma = log_alpha + log_beta
    log_gamma = log_gamma - _logsumexp(log_gamma, axis=1)[:, None]
    return np.exp(log_gamma)


def performance_metrics(returns: pd.Series, high_vol_mask: pd.Series) -> dict[str, float]:
    r = returns.dropna()
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and eq.iloc[-1] > 0 else 0.0
    ann_vol = float(r.std(ddof=1) * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 0 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0
    pct_high = float(high_vol_mask.reindex(r.index).fillna(False).mean())
    return {
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "pct_high": pct_high,
    }


def run_overlay(
    prices: pd.Series,
    p_high: pd.Series,
    cost_bps: float = COST_BPS,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Unthrottled SPY vs. next-day soft-throttle overlay using lagged filtered p_high."""
    rets = prices.pct_change().reindex(p_high.index)
    # Exposure for day t uses the filter through day t-1 only.
    exposure = (1.0 - THROTTLE_SLOPE * p_high).clip(MIN_EXPOSURE, 1.0).shift(1)
    exposure = exposure.fillna(1.0)
    turnover = exposure.diff().abs().fillna(0.0)
    overlay = exposure * rets - turnover * (cost_bps / 10_000.0)
    return rets, overlay, exposure


def main() -> None:
    prices, source = load_spy_prices()
    feat = build_features(prices)
    train_days = len(feat) // 2
    if train_days < 504 or len(feat) - train_days < 252:
        raise RuntimeError("Not enough observations to fit the HMM and evaluate out of sample.")

    train = feat.iloc[:train_days]
    mu = train.mean()
    sd = train.std(ddof=1).replace(0.0, 1.0)
    z_all = ((feat - mu) / sd).to_numpy()
    z_train = z_all[:train_days]

    hmm = fit_baum_welch(z_train)
    filtered = causal_forward_filter(z_all, hmm)
    smoothed = smoothed_posteriors(z_all, hmm)

    # Prefix check: P(S_t | y_1..y_t) must match a filter run on data through t only.
    prefix_len = min(400, len(z_all))
    prefix_filtered = causal_forward_filter(z_all[:prefix_len], hmm)
    if not np.allclose(prefix_filtered, filtered[:prefix_len], atol=1e-12):
        raise RuntimeError("Forward filter used information beyond the prefix.")

    p_high = pd.Series(filtered[:, 1], index=feat.index, name="p_high")
    p_high_smooth = pd.Series(smoothed[:, 1], index=feat.index, name="p_high_smooth")
    high_vol = p_high >= 0.5

    oos_index = feat.index[train_days:]
    bench_rets, overlay_rets, exposure = run_overlay(prices, p_high)
    bench_rets = bench_rets.loc[oos_index]
    overlay_rets = overlay_rets.loc[oos_index]
    exposure = exposure.loc[oos_index]
    oos_high = high_vol.loc[oos_index]

    bench = performance_metrics(bench_rets, oos_high)
    overlay = performance_metrics(overlay_rets, oos_high)

    raw_means = hmm.means * sd.to_numpy() + mu.to_numpy()
    raw_vars = hmm.variances * (sd.to_numpy() ** 2)

    filter_smooth_mae = float((p_high.loc[oos_index] - p_high_smooth.loc[oos_index]).abs().mean())

    print(f"Data source: {source}")
    print(f"Sample: {feat.index[0].date()} to {feat.index[-1].date()}  ({len(feat)} days)")
    print(
        f"HMM fit window: {train.index[0].date()} to {train.index[-1].date()}  "
        f"({train_days} days); overlay evaluated out of sample thereafter"
    )
    print(f"Baum-Welch iterations: {hmm.n_iter}   train log-likelihood: {hmm.loglik:.2f}")
    print("-" * 72)
    print("Fitted two-state Gaussian HMM (state 0 = low vol, state 1 = high vol)")
    print(f"Stationary state probs:  low={hmm.pi[0]:.3f}  high={hmm.pi[1]:.3f}")
    print("Transition matrix:")
    print(f"  low  -> low {hmm.A[0, 0]:.3f}   low  -> high {hmm.A[0, 1]:.3f}")
    print(f"  high -> low {hmm.A[1, 0]:.3f}   high -> high {hmm.A[1, 1]:.3f}")
    print(
        f"{'State':<10} {'Mean ret':>10} {'Ret vol':>10} {'Mean RV10':>12} {'RV10 vol':>10}"
    )
    for k, name in [(0, "Low vol"), (1, "High vol")]:
        print(
            f"{name:<10} {raw_means[k, 0]:>10.4%} {np.sqrt(raw_vars[k, 0]):>10.4%} "
            f"{raw_means[k, 1]:>11.2%} {np.sqrt(raw_vars[k, 1]):>10.2%}"
        )
    print("-" * 72)
    print("Causal forward filter used for the overlay: P(S_t | y_1, ..., y_t).")
    print(f"Prefix causality check passed on the first {prefix_len} observations.")
    print(
        f"OOS mean |filtered - smoothed| high-vol probability: {filter_smooth_mae:.4f}  "
        "(smoothed series is diagnostic only)"
    )
    print(
        f"Soft throttle: exposure_t = 1 - {THROTTLE_SLOPE:.2f} * p_high_(t-1), "
        f"floored at {MIN_EXPOSURE:.2f}; {COST_BPS:.0f} bps on |d exposure|"
    )
    print(
        f"OOS mean overlay exposure: {float(exposure.mean()):.3f}   "
        f"OOS days with filtered p_high >= 0.50: {float(oos_high.mean()):.1%}"
    )
    print("-" * 72)
    print(
        f"{'Book':<28} {'CAGR':>8} {'Ann Vol':>9} {'Sharpe':>8} {'Max DD':>9} {'% High-Vol':>12}"
    )
    for label, stats in [
        ("Unthrottled SPY", bench),
        ("Soft-throttle overlay", overlay),
    ]:
        print(
            f"{label:<28} {stats['cagr']:>7.2%} {stats['ann_vol']:>8.2%} "
            f"{stats['sharpe']:>8.2f} {stats['max_dd']:>8.2%} {stats['pct_high']:>11.1%}"
        )


if __name__ == "__main__":
    main()
