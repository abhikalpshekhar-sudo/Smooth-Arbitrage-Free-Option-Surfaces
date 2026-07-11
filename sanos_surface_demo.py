"""
SANOS-style smooth, strictly arbitrage-free option surface demo.

This script implements the core idea from:
Hans Buehler et al., "SANOS: Smooth strictly Arbitrage-free
Non-parametric Option Surfaces" (2026).

The calibration is formulated as a single linear program. It fits option
bid/ask quotes at observed maturities while enforcing martingale constraints
at each maturity and monotonicity in calendar time. The implementation is
kept self-contained and uses vectorized Black-Scholes matrices plus SciPy's
HiGHS linear-programming backend.

Run:
    python sanos_surface_demo.py

Outputs are written to ./figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parent
FIGURE_DIR = ROOT / "figures"


@dataclass(frozen=True)
class MarketSlice:
    """One maturity slice of normalized call quotes."""

    dte: int
    expiry: float
    strikes: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    mid: np.ndarray
    atm_variance: float


@dataclass(frozen=True)
class FitDiagnostics:
    objective: float
    max_abs_spread_error: float
    outside_quotes: int
    calendar_min_gap: float


def bs_call(spot: np.ndarray | float, strike: np.ndarray | float, variance: float) -> np.ndarray:
    """Vectorized Black-Scholes call with zero rates and forwards as spots."""

    spot_arr = np.asarray(spot, dtype=float)
    strike_arr = np.asarray(strike, dtype=float)
    variance_arr = np.asarray(variance, dtype=float)
    intrinsic = np.maximum(spot_arr - strike_arr, 0.0)

    safe_variance = np.maximum(variance_arr, 1e-14)
    vol_sqrt_t = np.sqrt(safe_variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(spot_arr / strike_arr) + 0.5 * safe_variance) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    smooth_value = spot_arr * ndtr(d1) - strike_arr * ndtr(d2)
    return np.where(variance_arr <= 1e-14, intrinsic, smooth_value)


def call_matrix(anchor_spots: np.ndarray, target_strikes: np.ndarray, variance: float) -> np.ndarray:
    """Rows are target strikes, columns are anchor spots."""

    return bs_call(anchor_spots[None, :], target_strikes[:, None], variance)


def implied_vol_from_price(price: float, strike: float, expiry: float, spot: float = 1.0) -> float:
    """Recover Black implied volatility from a normalized call price."""

    intrinsic = max(spot - strike, 0.0)
    upper = spot
    clipped_price = min(max(price, intrinsic + 1e-12), upper - 1e-12)

    def error(vol: float) -> float:
        return float(bs_call(spot, strike, vol * vol * expiry) - clipped_price)

    try:
        return brentq(error, 1e-4, 4.0, maxiter=100)
    except ValueError:
        return np.nan


def implied_vol_curve(prices: Iterable[float], strikes: Iterable[float], expiry: float) -> np.ndarray:
    return np.array([implied_vol_from_price(p, k, expiry) for p, k in zip(prices, strikes)])


def make_synthetic_market() -> list[MarketSlice]:
    """Create a non-proprietary, S&P-style quote panel with realistic smiles."""

    dtes = np.array([30, 60, 120, 250])
    expiries = dtes / 365.0
    atm_vols = np.array([0.205, 0.218, 0.232, 0.247])
    market = []

    for idx, (dte, expiry, atm_vol) in enumerate(zip(dtes, expiries, atm_vols)):
        left = 0.74 - 0.02 * idx
        right = 1.28 + 0.04 * idx
        strikes = np.linspace(left, right, 25 + 2 * idx)
        log_moneyness = np.log(strikes)

        smile = (
            atm_vol
            - 0.085 * log_moneyness
            + 0.36 * log_moneyness**2
            + 0.012 * np.sin(8.0 * log_moneyness + idx)
        )
        smile = np.clip(smile, 0.08, 0.75)
        clean_mid = bs_call(1.0, strikes, smile * smile * expiry)

        width = 0.0012 + 0.035 * clean_mid + 0.0025 * np.abs(log_moneyness)
        micro_noise = 0.10 * width * np.sin(np.arange(strikes.size) * 1.7 + 0.4 * idx)
        mid = np.maximum(clean_mid + micro_noise, np.maximum(1.0 - strikes, 0.0) + 1e-7)
        bid = np.maximum(mid - 0.5 * width, np.maximum(1.0 - strikes, 0.0))
        ask = mid + 0.5 * width

        market.append(
            MarketSlice(
                dte=int(dte),
                expiry=float(expiry),
                strikes=strikes,
                bid=bid,
                ask=ask,
                mid=0.5 * (bid + ask),
                atm_variance=float(atm_vol * atm_vol * expiry),
            )
        )

    return market


class SANOSSurface:
    """Linear-programmed SANOS-style option surface."""

    def __init__(
        self,
        market: list[MarketSlice],
        eta: float = 0.25,
        model_strike_count: int = 75,
        strike_min: float = 0.50,
        strike_max: float = 1.60,
    ) -> None:
        self.market = market
        self.eta = eta
        self.model_strikes = [
            np.linspace(strike_min, strike_max, model_strike_count) for _ in market
        ]
        self.c_mats: list[np.ndarray] = []
        self.u_mats: list[np.ndarray] = []
        self.r_mats: list[np.ndarray | None] = []
        self.q: list[np.ndarray] = []
        self.fitted_prices: list[np.ndarray] = []
        self.diagnostics: FitDiagnostics | None = None

        self._build_matrices()
        self._solve()

    def _build_matrices(self) -> None:
        for j, slice_ in enumerate(self.market):
            grid = self.model_strikes[j]
            smoothing_variance = self.eta * slice_.atm_variance

            self.c_mats.append(call_matrix(grid, slice_.strikes, smoothing_variance))
            self.u_mats.append(call_matrix(grid, grid, smoothing_variance))

            if j == 0:
                self.r_mats.append(None)
            else:
                prev_grid = self.model_strikes[j - 1]
                prev_variance = self.eta * self.market[j - 1].atm_variance
                self.r_mats.append(call_matrix(prev_grid, grid, prev_variance))

    @property
    def expiries(self) -> np.ndarray:
        return np.array([slice_.expiry for slice_ in self.market])

    def _solve(self) -> None:
        q_sizes = np.array([grid.size for grid in self.model_strikes])
        quote_sizes = np.array([slice_.strikes.size for slice_ in self.market])

        q_offsets = np.r_[0, np.cumsum(q_sizes[:-1])]
        total_q = int(q_sizes.sum())
        total_quotes = int(quote_sizes.sum())
        mid_pos_offsets = total_q + np.r_[0, np.cumsum(quote_sizes[:-1])]
        mid_neg_offsets = total_q + total_quotes + np.r_[0, np.cumsum(quote_sizes[:-1])]
        slack_low_offsets = total_q + 2 * total_quotes + np.r_[0, np.cumsum(quote_sizes[:-1])]
        slack_high_offsets = total_q + 3 * total_quotes + np.r_[0, np.cumsum(quote_sizes[:-1])]
        variable_count = int(total_q + 4 * total_quotes)

        c = np.zeros(variable_count)
        for j, slice_ in enumerate(self.market):
            width = np.maximum(slice_.ask - slice_.bid, 1e-6)
            weights = 1.0 / width
            n_quotes = slice_.strikes.size
            c[mid_pos_offsets[j] : mid_pos_offsets[j] + n_quotes] = weights
            c[mid_neg_offsets[j] : mid_neg_offsets[j] + n_quotes] = weights
            c[slack_low_offsets[j] : slack_low_offsets[j] + n_quotes] = 1_000.0 * weights
            c[slack_high_offsets[j] : slack_high_offsets[j] + n_quotes] = 1_000.0 * weights

        a_eq = []
        b_eq = []
        for j, grid in enumerate(self.model_strikes):
            row = np.zeros(variable_count)
            row[q_offsets[j] : q_offsets[j] + grid.size] = 1.0
            a_eq.append(row)
            b_eq.append(1.0)

            row = np.zeros(variable_count)
            row[q_offsets[j] : q_offsets[j] + grid.size] = grid
            a_eq.append(row)
            b_eq.append(1.0)

        for j, slice_ in enumerate(self.market):
            n_quotes = slice_.strikes.size
            q_slice = slice(q_offsets[j], q_offsets[j] + q_sizes[j])
            mid_pos_slice = slice(mid_pos_offsets[j], mid_pos_offsets[j] + n_quotes)
            mid_neg_slice = slice(mid_neg_offsets[j], mid_neg_offsets[j] + n_quotes)

            mid_fit = np.zeros((n_quotes, variable_count))
            mid_fit[:, q_slice] = self.c_mats[j]
            mid_fit[:, mid_pos_slice] = -np.eye(n_quotes)
            mid_fit[:, mid_neg_slice] = np.eye(n_quotes)
            a_eq.append(mid_fit)
            b_eq.append(slice_.mid)

        a_ub = []
        b_ub = []
        for j, slice_ in enumerate(self.market):
            n_quotes = slice_.strikes.size
            q_slice = slice(q_offsets[j], q_offsets[j] + q_sizes[j])
            low_slice = slice(slack_low_offsets[j], slack_low_offsets[j] + n_quotes)
            high_slice = slice(slack_high_offsets[j], slack_high_offsets[j] + n_quotes)

            lower = np.zeros((n_quotes, variable_count))
            lower[:, q_slice] = -self.c_mats[j]
            lower[:, low_slice] = -np.eye(n_quotes)
            a_ub.append(lower)
            b_ub.append(-slice_.bid)

            upper = np.zeros((n_quotes, variable_count))
            upper[:, q_slice] = self.c_mats[j]
            upper[:, high_slice] = -np.eye(n_quotes)
            a_ub.append(upper)
            b_ub.append(slice_.ask)

        for j in range(1, len(self.market)):
            current_grid = self.model_strikes[j]
            calendar = np.zeros((current_grid.size, variable_count))
            prev_slice = slice(q_offsets[j - 1], q_offsets[j - 1] + q_sizes[j - 1])
            current_slice = slice(q_offsets[j], q_offsets[j] + q_sizes[j])
            calendar[:, prev_slice] = self.r_mats[j]
            calendar[:, current_slice] = -self.u_mats[j]
            a_ub.append(calendar)
            b_ub.append(np.zeros(current_grid.size))

        bounds = [(1e-10, None)] * int(q_sizes.sum())
        bounds.extend([(0.0, None)] * int(4 * quote_sizes.sum()))

        result = linprog(
            c=c,
            A_ub=np.vstack(a_ub),
            b_ub=np.concatenate(b_ub),
            A_eq=np.vstack(a_eq),
            b_eq=np.concatenate([np.atleast_1d(values) for values in b_eq]),
            bounds=bounds,
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"Linear program failed: {result.message}")

        solution = result.x
        self.q = [
            solution[q_offsets[j] : q_offsets[j] + q_sizes[j]]
            for j in range(len(self.market))
        ]
        self.fitted_prices = [self.c_mats[j] @ self.q[j] for j in range(len(self.market))]

        spread_scaled_errors = []
        outside_quotes = 0
        for slice_, fitted in zip(self.market, self.fitted_prices):
            spread = np.maximum(slice_.ask - slice_.bid, 1e-6)
            outside = np.maximum(slice_.bid - fitted, 0.0) + np.maximum(fitted - slice_.ask, 0.0)
            outside_quotes += int(np.count_nonzero(outside > 1e-8))
            spread_scaled_errors.append(np.abs(fitted - slice_.mid) / spread)

        calendar_gaps = []
        for j in range(1, len(self.market)):
            lhs = self.u_mats[j] @ self.q[j]
            rhs = self.r_mats[j] @ self.q[j - 1]
            calendar_gaps.append(float(np.min(lhs - rhs)))

        self.diagnostics = FitDiagnostics(
            objective=float(result.fun),
            max_abs_spread_error=float(np.max(np.concatenate(spread_scaled_errors))),
            outside_quotes=outside_quotes,
            calendar_min_gap=float(min(calendar_gaps)) if calendar_gaps else np.nan,
        )

    def price_at_expiry(self, expiry_index: int, strikes: np.ndarray) -> np.ndarray:
        slice_ = self.market[expiry_index]
        grid = self.model_strikes[expiry_index]
        matrix = call_matrix(grid, np.asarray(strikes, dtype=float), self.eta * slice_.atm_variance)
        return matrix @ self.q[expiry_index]

    def price(self, expiry: float, strikes: np.ndarray) -> np.ndarray:
        strikes = np.asarray(strikes, dtype=float)
        expiries = self.expiries

        if expiry <= expiries[0]:
            return self.price_at_expiry(0, strikes)
        if expiry >= expiries[-1]:
            return self.price_at_expiry(len(expiries) - 1, strikes)

        left = int(np.searchsorted(expiries, expiry) - 1)
        alpha = (expiry - expiries[left]) / (expiries[left + 1] - expiries[left])
        return (1.0 - alpha) * self.price_at_expiry(left, strikes) + alpha * self.price_at_expiry(
            left + 1, strikes
        )


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#d9dde7", linewidth=0.8, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_call_fit(surface: SANOSSurface, expiry_index: int) -> Path:
    slice_ = surface.market[expiry_index]
    dense_strikes = np.linspace(slice_.strikes.min(), slice_.strikes.max(), 300)
    dense_fit = surface.price_at_expiry(expiry_index, dense_strikes)

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=180)
    ax.fill_between(slice_.strikes, slice_.bid, slice_.ask, color="#9bb8d3", alpha=0.38, label="bid/ask")
    ax.plot(slice_.strikes, slice_.mid, "o", color="#23395b", markersize=3.6, label="market mid")
    ax.plot(dense_strikes, dense_fit, color="#c44536", linewidth=2.3, label="SANOS fit")
    style_axes(ax, f"Call fit inside bid/ask - {slice_.dte} DTE", "normalized strike K/F", "call price / F")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    path = FIGURE_DIR / f"sanos_call_fit_{slice_.dte}d.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_iv_fit(surface: SANOSSurface, expiry_index: int) -> Path:
    slice_ = surface.market[expiry_index]
    dense_strikes = np.linspace(slice_.strikes.min(), slice_.strikes.max(), 220)
    dense_fit = surface.price_at_expiry(expiry_index, dense_strikes)

    bid_iv = implied_vol_curve(slice_.bid, slice_.strikes, slice_.expiry)
    ask_iv = implied_vol_curve(slice_.ask, slice_.strikes, slice_.expiry)
    mid_iv = implied_vol_curve(slice_.mid, slice_.strikes, slice_.expiry)
    fit_iv = implied_vol_curve(dense_fit, dense_strikes, slice_.expiry)

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=180)
    ax.fill_between(slice_.strikes, bid_iv, ask_iv, color="#d6a84f", alpha=0.35, label="bid/ask IV")
    ax.plot(slice_.strikes, mid_iv, "o", color="#2f3e46", markersize=3.5, label="market mid IV")
    ax.plot(dense_strikes, fit_iv, color="#006d77", linewidth=2.3, label="SANOS fit IV")
    style_axes(ax, f"Implied-volatility smile - {slice_.dte} DTE", "normalized strike K/F", "Black implied volatility")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    path = FIGURE_DIR / f"sanos_iv_fit_{slice_.dte}d.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residuals(surface: SANOSSurface, expiry_index: int) -> Path:
    slice_ = surface.market[expiry_index]
    fitted = surface.fitted_prices[expiry_index]
    spread = np.maximum(slice_.ask - slice_.bid, 1e-8)
    residual = (fitted - slice_.mid) / spread

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=180)
    colors = np.where(np.abs(residual) <= 0.5, "#2a9d8f", "#c44536")
    ax.axhspan(-0.5, 0.5, color="#2a9d8f", alpha=0.09, label="inside bid/ask")
    ax.axhline(0.0, color="#38424f", linewidth=1.0)
    ax.bar(slice_.strikes, residual, width=np.diff(slice_.strikes).mean() * 0.72, color=colors, alpha=0.9)
    style_axes(ax, f"Spread-scaled residuals - {slice_.dte} DTE", "normalized strike K/F", "(fit - mid) / spread")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    path = FIGURE_DIR / f"sanos_residuals_{slice_.dte}d.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_surface_heatmap(surface: SANOSSurface) -> Path:
    strike_grid = np.linspace(0.70, 1.35, 180)
    expiry_grid = np.linspace(surface.expiries[0], surface.expiries[-1], 90)
    prices = np.vstack([surface.price(expiry, strike_grid) for expiry in expiry_grid])

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=180)
    mesh = ax.pcolormesh(strike_grid, expiry_grid * 365.0, prices, shading="auto", cmap="viridis")
    for slice_ in surface.market:
        ax.scatter(slice_.strikes, np.full_like(slice_.strikes, slice_.dte), s=5, color="white", alpha=0.75)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("call price / F")
    style_axes(ax, "Interpolated option price surface", "normalized strike K/F", "days to expiry")
    fig.tight_layout()
    path = FIGURE_DIR / "sanos_surface_heatmap.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_density_weights(surface: SANOSSurface) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.3), dpi=180)
    for slice_, grid, q in zip(surface.market, surface.model_strikes, surface.q):
        ax.plot(grid, q, linewidth=1.8, marker="o", markersize=2.2, label=f"{slice_.dte} DTE")
    style_axes(ax, "Fitted martingale transition weights", "model strike grid", "probability mass")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    path = FIGURE_DIR / "sanos_density_weights.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_figures(surface: SANOSSurface, fixed_expiry_index: int = 1) -> list[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    return [
        plot_call_fit(surface, fixed_expiry_index),
        plot_iv_fit(surface, fixed_expiry_index),
        plot_residuals(surface, fixed_expiry_index),
        plot_surface_heatmap(surface),
        plot_density_weights(surface),
    ]


def main() -> None:
    market = make_synthetic_market()
    surface = SANOSSurface(market, eta=0.25, model_strike_count=75, strike_min=0.50, strike_max=1.60)
    paths = generate_all_figures(surface, fixed_expiry_index=1)

    diag = surface.diagnostics
    assert diag is not None
    print("SANOS-style surface calibration complete")
    print(f"LP objective: {diag.objective:.6f}")
    print(f"Maximum absolute spread-scaled error: {diag.max_abs_spread_error:.4f}")
    print(f"Quotes outside bid/ask: {diag.outside_quotes}")
    print(f"Minimum calendar-arbitrage gap: {diag.calendar_min_gap:.3e}")
    print("Generated figures:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
