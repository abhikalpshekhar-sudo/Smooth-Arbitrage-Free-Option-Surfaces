# SANOS Smooth Arbitrage-Free Option Surface Demo

This repository-style demo implements a compact version of the idea in Hans Buehler et al.,
**"SANOS: Smooth strictly Arbitrage-free Non-parametric Option Surfaces"** (2026).

The model represents each maturity slice as a convex combination of Black-Scholes call kernels
anchored on a model strike grid. The unknown weights are fitted through a single linear program,
with bid/ask quote violations handled directly as linear slack variables. The resulting surface is
smooth in strike and linearly interpolated across maturities.

## Why this is resume-ready

- Vectorized Black-Scholes kernel matrices replace nested calibration loops.
- Calibration uses `scipy.optimize.linprog` with the HiGHS backend rather than a fragile CVXPY setup.
- The LP enforces martingale constraints at each maturity and calendar monotonicity between maturities.
- Bid/ask spreads are incorporated directly in the objective, so the fit is evaluated in economically
  meaningful units.
- The script produces publication-style diagnostics: call-price fit, implied-volatility fit,
  spread-scaled residuals, interpolated surface heatmap, and fitted transition weights.

## Run

```bash
python sanos_surface_demo.py
```

The script uses a synthetic normalized quote panel, so it can be shared publicly without proprietary
market data. Replace `make_synthetic_market()` with a real quote loader to calibrate to exchange data.

## Figures

Final demo calibration:

- LP objective: `7.725596`
- Maximum absolute spread-scaled error: `0.2668`
- Quotes outside bid/ask: `0`
- Minimum calendar-arbitrage gap: `1.399e-06`

### Call-price fit at a fixed maturity

![Call fit](figures/sanos_call_fit_60d.png)

### Implied-volatility smile at the same maturity

![IV fit](figures/sanos_iv_fit_60d.png)

### Residuals scaled by bid/ask spread

![Residuals](figures/sanos_residuals_60d.png)

### Interpolated surface

![Surface heatmap](figures/sanos_surface_heatmap.png)

### Fitted transition weights

![Density weights](figures/sanos_density_weights.png)

## Notes

This is a research implementation, not a production trading model. The synthetic data generator is
designed to demonstrate the calibration mechanics and visual diagnostics. For production use, add
data cleaning, forward/discount bootstrapping, dividend treatment, exchange-specific quote filters,
and more extensive arbitrage diagnostics.
