# empirical-studies

Independent quantitative research archive from **NullHypothesisLab-Signal**. The notebooks and scripts here document small, self-contained empirical studies in market microstructure, statistical arbitrage, and systematic trading systems.

Each study is a single Python file. Scripts that need market data try `yfinance` first and fall back to a deterministic synthetic series, so they run offline.

## Studies

| Study | File | What it tests |
| --- | --- | --- |
| 01 | [`study_01_pairs_kalman.py`](study_01_pairs_kalman.py) | Engle-Granger cointegration on XLF/KBE, then static OLS, 60-day rolling OLS, and a linear Kalman filter for a dollar-neutral pairs book. |
| 02 | [`study_02_sector_momentum.py`](study_02_sector_momentum.py) | Cross-sectional 12-1 momentum across 10 US sector ETFs: long-only top-3, equal-weight long-short, and inverse-vol long-short, with monthly rebalancing and 5 bp costs. |
| 03 | [`study_03_hmm_regimes.py`](study_03_hmm_regimes.py) | Two-state Gaussian HMM (Baum-Welch) on SPY daily returns and 10-day realized volatility. Uses **causal forward filtering** only, then compares unthrottled SPY with a soft-throttle overlay that cuts exposure as filtered high-vol probability rises. |
| 04 | [`study_04_options_pricer.py`](study_04_options_pricer.py) | Black-Scholes-Merton prices and Greeks, CRR binomial trees (European and American), CRR convergence to BSM, American put early-exercise premium, Newton/Brent implied volatility, a sample IV surface, and Greek sensitivity in calm vs. stressed vol. |

## Setup

Python 3.10+ is sufficient.

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` pins the import names only:

- `numpy`
- `pandas`
- `statsmodels`
- `scipy`
- `yfinance`

## Run

From the repository root:

```bash
python study_01_pairs_kalman.py
python study_02_sector_momentum.py
python study_03_hmm_regimes.py
python study_04_options_pricer.py
```

Study 04 is fully deterministic and does not download market data.

## Notes on methodology

- **Study 01.** Formation uses the first 252 sessions. The Kalman filter tracks a time-varying intercept and hedge ratio; z-scores come from the filter innovation. Backtests are next-bar and dollar-neutral, with 5 bp one-way costs.
- **Study 02.** Momentum is the 252-day return skipping the most recent 21 days. Weights update on month-end and are held until the next rebalance. Reported break-even cost is gross P&L per unit turnover.
- **Study 03.** HMM parameters are estimated on the first half of the sample. State probabilities at day *t* are the forward-filter values \(P(S_t \mid y_1,\ldots,y_t)\). Exposure on day *t* is set from the previous day's filtered high-vol probability and is scaled linearly from 1.00 down toward 0.30. Metrics are CAGR, annualized volatility, Sharpe, max drawdown, and the share of out-of-sample days classified as high-vol.
- **Study 04.** CRR European prices are compared with BSM at \(N = 25, 50, 100, 200, 400\) steps, with a consecutive-N panel that shows even/odd oscillation. With \(r = 4.5\%\) and \(q = 0\), the American put carries an early-exercise premium and the non-dividend American call matches the European value. Implied vols are recovered from a synthetic skew/smile across moneyness 0.85–1.15 and maturities of 30, 90, and 180 days.

## License

Research code for archival and replication. No warranty; not investment advice.
