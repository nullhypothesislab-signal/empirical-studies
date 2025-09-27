"""Study 04: Black-Scholes-Merton, CRR Binomial Trees, and Implied Volatility.

Closed-form European Black-Scholes-Merton prices and Greeks, a Cox-Ross-Rubinstein
binomial tree for European and American exercise, and implied-volatility inversion
by Newton-Raphson with a Brent fallback. Demonstrates CRR convergence to
Black-Scholes, American early-exercise premia, a sample IV surface, and Greek
sensitivity across calm versus stressed volatility regimes.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    if np.isscalar(x):
        return 0.5 * (1.0 + math.erf(float(x) / SQRT_2))
    x_arr = np.asarray(x, dtype=float)
    erf_vec = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + erf_vec(x_arr / SQRT_2))


def norm_pdf(x: float | np.ndarray) -> float | np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    out = INV_SQRT_2PI * np.exp(-0.5 * x_arr * x_arr)
    if np.isscalar(x):
        return float(out)
    return out


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
) -> tuple[float, float]:
    if maturity <= 0.0 or vol <= 0.0:
        raise ValueError("maturity and vol must be positive")
    sqrt_t = math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    return d1, d2


def bsm_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    option: str = "call",
) -> float:
    """Black-Scholes-Merton European price with continuous dividend yield."""
    if maturity <= 0.0:
        if option == "call":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    if option == "call":
        return spot * df_q * float(norm_cdf(d1)) - strike * df_r * float(norm_cdf(d2))
    if option == "put":
        return strike * df_r * float(norm_cdf(-d2)) - spot * df_q * float(norm_cdf(-d1))
    raise ValueError("option must be 'call' or 'put'")


def bsm_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    option: str = "call",
) -> dict[str, float]:
    """Delta, Gamma, Vega (per 1.00 vol), Theta (per calendar day), Rho (per 1.00 rate)."""
    d1, d2 = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    pdf = float(norm_pdf(d1))
    sqrt_t = math.sqrt(maturity)

    gamma = df_q * pdf / (spot * vol * sqrt_t)
    vega = spot * df_q * pdf * sqrt_t
    if option == "call":
        delta = df_q * float(norm_cdf(d1))
        theta_ann = (
            -spot * df_q * pdf * vol / (2.0 * sqrt_t)
            - rate * strike * df_r * float(norm_cdf(d2))
            + dividend * spot * df_q * float(norm_cdf(d1))
        )
        rho = strike * maturity * df_r * float(norm_cdf(d2))
    elif option == "put":
        delta = df_q * (float(norm_cdf(d1)) - 1.0)
        theta_ann = (
            -spot * df_q * pdf * vol / (2.0 * sqrt_t)
            + rate * strike * df_r * float(norm_cdf(-d2))
            - dividend * spot * df_q * float(norm_cdf(-d1))
        )
        rho = -strike * maturity * df_r * float(norm_cdf(-d2))
    else:
        raise ValueError("option must be 'call' or 'put'")

    return {
        "price": bsm_price(spot, strike, maturity, rate, dividend, vol, option),
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta_ann / 365.0,
        "rho": rho,
    }


def crr_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    n_steps: int,
    option: str = "call",
    exercise: str = "european",
) -> float:
    """Cox-Ross-Rubinstein binomial price, European or American exercise."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    dt = maturity / n_steps
    up = math.exp(vol * math.sqrt(dt))
    down = 1.0 / up
    growth = math.exp((rate - dividend) * dt)
    disc = math.exp(-rate * dt)
    p_up = (growth - down) / (up - down)
    if not 0.0 < p_up < 1.0:
        raise ValueError("risk-neutral probability is outside (0, 1); increase n_steps")
    p_down = 1.0 - p_up

    j = np.arange(n_steps + 1)
    spots = spot * (up ** (n_steps - j)) * (down ** j)
    if option == "call":
        values = np.maximum(spots - strike, 0.0)
    elif option == "put":
        values = np.maximum(strike - spots, 0.0)
    else:
        raise ValueError("option must be 'call' or 'put'")

    american = exercise == "american"
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p_up * values[:-1] + p_down * values[1:])
        if american:
            j = np.arange(step + 1)
            spots = spot * (up ** (step - j)) * (down ** j)
            intrinsic = np.maximum(spots - strike, 0.0) if option == "call" else np.maximum(strike - spots, 0.0)
            values = np.maximum(values, intrinsic)
    return float(values[0])


def implied_vol(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    option: str = "call",
    tol: float = 1e-10,
    max_iter: int = 50,
) -> float:
    """Newton-Raphson implied volatility with a Brent fallback on (1e-6, 5.0)."""
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    if option == "call":
        lower = max(spot * df_q - strike * df_r, 0.0)
        upper = spot * df_q
    else:
        lower = max(strike * df_r - spot * df_q, 0.0)
        upper = strike * df_r
    if price < lower - 1e-12 or price > upper + 1e-12:
        raise ValueError("price is outside no-arbitrage bounds")

    sigma = 0.20
    for _ in range(max_iter):
        model = bsm_price(spot, strike, maturity, rate, dividend, sigma, option)
        diff = model - price
        if abs(diff) < tol:
            return float(sigma)
        vega = bsm_greeks(spot, strike, maturity, rate, dividend, sigma, option)["vega"]
        if vega < 1e-12:
            break
        sigma = sigma - diff / vega
        if sigma <= 1e-6 or sigma > 5.0 or not math.isfinite(sigma):
            break

    def objective(vol: float) -> float:
        return bsm_price(spot, strike, maturity, rate, dividend, vol, option) - price

    return float(brentq(objective, 1e-6, 5.0, xtol=1e-12))


def smile_vol(moneyness: float, maturity: float) -> float:
    """Synthetic equity smile: downside skew, convex wings, mild term structure."""
    skew = 0.18 - 0.10 * (moneyness - 1.0) + 0.35 * (moneyness - 1.0) ** 2
    term = 0.02 * math.sqrt(maturity)
    return max(0.05, skew + term)


def print_convergence(spot: float, strike: float, maturity: float, rate: float, dividend: float, vol: float) -> None:
    bs_call = bsm_price(spot, strike, maturity, rate, dividend, vol, "call")
    bs_put = bsm_price(spot, strike, maturity, rate, dividend, vol, "put")
    print("A) CRR European convergence to Black-Scholes-Merton")
    print(
        f"   Contract: S={spot:.1f}  K={strike:.1f}  T={maturity:.2f}y  "
        f"r={rate:.2%}  q={dividend:.2%}  sigma={vol:.2%}"
    )
    print(f"   BSM call={bs_call:.6f}   BSM put={bs_put:.6f}")
    print(f"   {'N':>6} {'CRR Call':>12} {'Call Err':>12} {'CRR Put':>12} {'Put Err':>12}")
    prev_call_err = None
    sign_flips = 0
    for n_steps in (25, 50, 100, 200, 400):
        crr_call = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "call", "european")
        crr_put = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "put", "european")
        call_err = crr_call - bs_call
        put_err = crr_put - bs_put
        print(f"   {n_steps:>6} {crr_call:>12.6f} {call_err:>+12.6f} {crr_put:>12.6f} {put_err:>+12.6f}")
        if prev_call_err is not None and call_err * prev_call_err < 0:
            sign_flips += 1
        prev_call_err = call_err
    print(f"   Call error sign changes across successive N: {sign_flips} (oscillating convergence)")
    print("   Even/odd oscillation at fixed ATM contract, N = 25..32:")
    print(f"   {'N':>6} {'CRR Call':>12} {'Call Err':>12}")
    for n_steps in range(25, 33):
        crr_call = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "call", "european")
        print(f"   {n_steps:>6} {crr_call:>12.6f} {crr_call - bs_call:>+12.6f}")


def print_early_exercise(spot: float, strike: float, maturity: float, rate: float, vol: float) -> None:
    n_steps = 400
    dividend = 0.0
    euro_put = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "put", "european")
    amer_put = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "put", "american")
    euro_call = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "call", "european")
    amer_call = crr_price(spot, strike, maturity, rate, dividend, vol, n_steps, "call", "american")
    bsm_put = bsm_price(spot, strike, maturity, rate, dividend, vol, "put")
    bsm_call = bsm_price(spot, strike, maturity, rate, dividend, vol, "call")

    print("B) American vs. European early-exercise premium (q = 0)")
    print(
        f"   Contract: S={spot:.1f}  K={strike:.1f}  T={maturity:.2f}y  "
        f"r={rate:.2%}  sigma={vol:.2%}  N={n_steps}"
    )
    print(f"   {'Claim':<22} {'European':>12} {'American':>12} {'Premium':>12}")
    print(f"   {'CRR put':<22} {euro_put:>12.6f} {amer_put:>12.6f} {amer_put - euro_put:>12.6f}")
    print(f"   {'CRR call':<22} {euro_call:>12.6f} {amer_call:>12.6f} {amer_call - euro_call:>12.6f}")
    print(f"   BSM European put={bsm_put:.6f}   BSM European call={bsm_call:.6f}")
    print("   Positive rates make the American put premium strictly positive;")
    print("   a non-dividend American call has zero early-exercise premium.")


def print_iv_surface(spot: float, rate: float, dividend: float) -> None:
    moneyness = np.round(np.arange(0.85, 1.151, 0.05), 2)
    maturities_days = (30, 90, 180)
    print("C) Implied-volatility inversion and sample surface")
    print("   Market prices generated from a synthetic skew/smile, then inverted.")
    print("   Newton-Raphson with Brent fallback; recovered Black-Scholes IV.")
    header = f"   {'K/S':>6}" + "".join(f"{f'{d}d':>10}" for d in maturities_days)
    print(header)
    max_abs_err = 0.0
    for m in moneyness:
        row = f"   {m:>6.2f}"
        for days in maturities_days:
            maturity = days / 365.0
            strike = spot * float(m)
            true_vol = smile_vol(float(m), maturity)
            # Puts for K/S < 1, calls otherwise, matching a typical OTM quoting convention.
            option = "put" if m < 1.0 else "call"
            px = bsm_price(spot, strike, maturity, rate, dividend, true_vol, option)
            recovered = implied_vol(px, spot, strike, maturity, rate, dividend, option)
            max_abs_err = max(max_abs_err, abs(recovered - true_vol))
            row += f"{recovered:>10.2%}"
        print(row)
    print(f"   Max |recovered IV - generating IV|: {max_abs_err:.2e}")

    # Force the Brent path once so the fallback is exercised, not just defined.
    deep_otm_put = bsm_price(spot, spot * 0.70, 30.0 / 365.0, rate, dividend, 0.35, "put")
    brent_iv = implied_vol(deep_otm_put, spot, spot * 0.70, 30.0 / 365.0, rate, dividend, "put")
    print(f"   Deep OTM 30d 70-strike put IV (Newton/Brent): {brent_iv:.2%}")


def print_greeks_regimes(spot: float, strike: float, maturity: float, rate: float, dividend: float) -> None:
    print("D) BSM Greeks across calm vs. stressed volatility regimes")
    print(
        f"   ATM contract: S={spot:.1f}  K={strike:.1f}  T={maturity:.2f}y  "
        f"r={rate:.2%}  q={dividend:.2%}"
    )
    print("   Vega per 1.00 vol; Theta per calendar day; Rho per 1.00 rate.")
    print(
        f"   {'Regime':<10} {'Type':<6} {'Price':>9} {'Delta':>8} {'Gamma':>8} "
        f"{'Vega':>8} {'Theta':>9} {'Rho':>8}"
    )
    for regime, vol in (("Calm", 0.16), ("Stressed", 0.32)):
        for option in ("call", "put"):
            g = bsm_greeks(spot, strike, maturity, rate, dividend, vol, option)
            print(
                f"   {regime:<10} {option:<6} {g['price']:>9.4f} {g['delta']:>8.4f} "
                f"{g['gamma']:>8.4f} {g['vega']:>8.4f} {g['theta']:>9.4f} {g['rho']:>8.4f}"
            )


def main() -> None:
    spot = 100.0
    strike = 100.0
    maturity = 1.0
    rate = 0.045
    dividend = 0.0
    vol = 0.20

    print("Study 04: Black-Scholes-Merton, CRR trees, implied volatility")
    print("=" * 72)
    print_convergence(spot, strike, maturity, rate, dividend, vol)
    print("-" * 72)
    print_early_exercise(spot, strike, maturity, rate, vol)
    print("-" * 72)
    print_iv_surface(spot, rate, dividend=0.01)
    print("-" * 72)
    print_greeks_regimes(spot, strike, maturity=90.0 / 365.0, rate=rate, dividend=0.01)
    print("=" * 72)
    print("Put-call parity check (BSM, 1y ATM, q=0):")
    call = bsm_price(spot, strike, maturity, rate, dividend, vol, "call")
    put = bsm_price(spot, strike, maturity, rate, dividend, vol, "put")
    parity = call - put - (spot * math.exp(-dividend * maturity) - strike * math.exp(-rate * maturity))
    print(f"   C - P - (S e^(-qT) - K e^(-rT)) = {parity:.3e}")


if __name__ == "__main__":
    main()
