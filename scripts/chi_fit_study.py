#!/usr/bin/env python
"""Taylor susceptibilities from quark (mean-field) and sigma-meson pressures.

Integrates full model-selection diagnostics (AICc, BIC, LOOCV),
second-derivative sensitivity, per-temperature fit tables, and
polynomial fit plots from the standalone fitting script.
"""

import os
import sys
import time
import math
import argparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch_thermo_diquark as thermo
# Pressures/residuals must use the module that did the gap solve: its
# globals (Lambda, Gs, m0, Gv, form factor) are set by thermo.solve_point*.
mf = thermo.mf


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu"
)

MU_MAX = 1.0
N_MU = 10
MU_FRAC = np.linspace(0.0, MU_MAX, N_MU)

TRANGE = np.concatenate([
    np.linspace(10.0, 180.0, 1, endpoint=False),
    np.linspace(180.0, 270.0, 25, endpoint=False),
    np.linspace(270.0, 500.0, 1)
])

DIQ_KW = dict(device=DEVICE, N_p=584, N_k=90, dz_deposit=0.5)

FIT_ORDERS = list(range(2, 19, 2))
PLOT_MAX_ORDER = 8

# Indices of representative temperatures for fit plots.
# First, middle, and last temperature in TRANGE.
PLOT_T_INDICES = [0, len(TRANGE) // 2, len(TRANGE) - 1]




# ============================================================
# FITTING UTILITIES
# ============================================================

def design_matrix(z, degree):
    """Columns z^0, z^2, z^4, ... z^degree (even powers only)."""
    return np.column_stack([
        z**p for p in range(0, degree + 1, 2)
    ])


def fit_model(z, y, degree):
    X = design_matrix(z, degree)
    coeff, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    # Compute reduced QR once here; Q is reused for LOOCV leverage.
    Q, _ = np.linalg.qr(X, mode="reduced")
    return coeff, X, Q, rank


def coefficients_to_chis(coeff, degree, scale, temp):
    """
    Convert polynomial coefficients b_n (fit in z = x/scale, x = mu)
    to the dimensionless Taylor susceptibilities:

        chi_n = d^n(P/T^4) / d(mu/T)^n |_{mu=0}
              = T^n * d^n(P/T^4) / d(mu)^n |_{mu=0}
              = n! * b_n / scale^n * T^n

    The fit variable is x = mu (MeV), so derivatives w.r.t. mu carry
    units of MeV^{-n}.  Multiplying by T^n restores dimensionlessness.
    """
    return np.array([
        math.factorial(n) * coeff[n // 2] / scale**n * temp**n
        for n in range(2, degree + 1, 2)
    ])


def second_derivative_at_zero(coeff, scale, order=2):
    """
    d^order y / dx^order at x=0, where y is expressed in z=x/scale.
    Only even orders are non-zero for even polynomials.
    """
    if order % 2:
        return 0.0
    k = order // 2
    # coeff may be shorter than k+1 when lstsq returns a minimum-norm
    # solution with fewer non-zero entries — treat missing terms as zero.
    if k >= len(coeff):
        return 0.0
    return math.factorial(order) * float(coeff[k]) / scale**order


# ============================================================
# CORE FITTING FUNCTION
# ============================================================

def fit_chis(P, fit_orders):
    """
    Fit P/T^4 as an even polynomial in mu*T for each temperature.

    Returns a dict keyed by degree, each containing per-temperature
    arrays for chi_n, uncertainties, goodness-of-fit metrics,
    model-selection scores, and the second derivative at mu=0.
    """
    n_T = len(TRANGE)

    results = {}
    for degree in fit_orders:
        nc = degree // 2
        results[degree] = {
            "chis":     np.full((n_T, nc), np.nan),
            "errs":     np.full((n_T, nc), np.nan),
            "rmse":     np.full(n_T, np.nan),
            "r2":       np.full(n_T, np.nan),
            "aicc":     np.full(n_T, np.nan),
            "bic":      np.full(n_T, np.nan),
            "loo_rmse": np.full(n_T, np.nan),
            "rank":     np.full(n_T, -1, dtype=int),
            "coeff":    [None] * n_T,
            "scale":    np.full(n_T, np.nan),
            # Second derivative of (P/T^4) w.r.t. mu at mu=0,
            # and the equivalent chi_2-normalised form T^2 * d^2y/dx^2.
            "d2_dx2":   np.full(n_T, np.nan),
            "d2_dmu2":  np.full(n_T, np.nan),
            # AICc-best order flag (filled after all degrees are done).
            "best_aicc": np.zeros(n_T, dtype=bool),
        }

    for iT, temp in enumerate(TRANGE):
        x = np.asarray(MU_FRAC, dtype=float) * temp
        y = np.asarray(P[:, iT], dtype=float) / temp**4

        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        idx = np.argsort(x)
        x, y = x[idx], y[idx]

        n = len(y)
        if n == 0:
            continue

        scale = np.max(np.abs(x))
        if scale == 0:
            continue

        z = x / scale
        y_mean = np.mean(y)
        sst = np.sum((y - y_mean) ** 2)

        for degree in fit_orders:
            k = degree // 2 + 1  # number of coefficients (b0, b2, ...)

            # Always fit — lstsq finds the minimum-norm solution even when
            # n < k (overdetermined in coefficients), exactly as the first
            # script does.  We never skip a degree.
            coeff, X, Q, rank = fit_model(z, y, degree)
            r = results[degree]
            r["rank"][iT] = rank
            r["scale"][iT] = scale
            r["coeff"][iT] = coeff

            y_pred = X @ coeff
            residuals = y - y_pred
            rss = np.sum(residuals ** 2)

            r["chis"][iT] = coefficients_to_chis(coeff, degree, scale, temp)
            r["rmse"][iT] = np.sqrt(rss / n)
            r["r2"][iT] = 1.0 - rss / sst if sst > 0 else np.nan

            # d^n(P/T^4)/d(mu)^n at mu=0, from the z-space coefficient.
            d2 = second_derivative_at_zero(coeff, scale, order=2)
            r["d2_dx2"][iT] = d2
            # True dimensionless chi_2 = T^2 * d^2(P/T^4)/d(mu)^2
            r["d2_dmu2"][iT] = temp**2 * d2

            # Covariance and LOOCV are only valid when the system is
            # overdetermined (n > k).  Skip both cheaply when n <= k.
            dof = n - k
            if dof > 0:
                # Cheap diagonal covariance via SVD: pinv(X^T X)_ii = sum_j (V_ij/s_j)^2
                # Avoids the full matrix pinv; only diagonal entries needed.
                _, sv, Vt = np.linalg.svd(X, full_matrices=False)
                tol = sv.max() * max(X.shape) * np.finfo(float).eps
                inv_sv = np.where(sv > tol, 1.0 / sv, 0.0)
                VS = Vt.T * inv_sv          # shape (k, k)
                pinv_diag = np.sum(VS**2, axis=1)   # diagonal of pinv(X^T X)

                sigma2 = rss / dof
                for j, power in enumerate(range(2, degree + 1, 2)):
                    ci = power // 2
                    if ci < len(pinv_diag):
                        # Include T^power to match the chi_n normalisation.
                        r["errs"][iT, j] = (
                            math.factorial(power) / scale**power * temp**power
                            * np.sqrt(max(0.0, sigma2 * pinv_diag[ci]))
                        )

                # LOOCV: reuse Q already computed in fit_model.
                leverage = np.sum(Q**2, axis=1)
                denom = 1.0 - leverage
                if np.all(np.abs(denom) > 1e-10):
                    r["loo_rmse"][iT] = np.sqrt(
                        np.mean((residuals / denom) ** 2)
                    )

            # Model-selection metrics.
            # AICc shows inf (not nan) when n <= k+1, matching first script.
            rss_safe = max(rss, np.finfo(float).tiny)
            aic = n * np.log(rss_safe / n) + 2 * k
            r["bic"][iT] = n * np.log(rss_safe / n) + k * np.log(n)
            denom_aicc = n - k - 1
            if denom_aicc > 0:
                r["aicc"][iT] = aic + 2 * k * (k + 1) / denom_aicc
            else:
                r["aicc"][iT] = np.inf

    # Mark the AICc-best order at each temperature.
    for iT in range(n_T):
        best_aicc = np.inf
        best_deg = None
        for degree in fit_orders:
            v = results[degree]["aicc"][iT]
            if np.isfinite(v) and v < best_aicc:
                best_aicc = v
                best_deg = degree
        if best_deg is not None:
            results[best_deg]["best_aicc"][iT] = True

    return results


# ============================================================
# DIAGNOSTIC PRINTING
# ============================================================

def _best_order(results, fit_orders, iT):
    """Return the AICc-best fit order at temperature index iT, or None."""
    valid = [
        (d, results[d]["aicc"][iT])
        for d in fit_orders
        if np.isfinite(results[d]["aicc"][iT])
    ]
    if not valid:
        return None
    return min(valid, key=lambda x: x[1])[0]


def print_best_order_summary(results_q, results_d, fit_orders, T):
    """
    Single compact table: for every temperature show the AICc-best
    polynomial order for quarks and the sigma channel side by side.

    T [MeV] | Best order (quarks) | Best order (sigma)
    """
    print("\nAICc BEST-ORDER SUMMARY")
    print("-" * 46)
    print(f"{'T [MeV]':>10}  {'Quarks':>10}  {'Sigma':>10}")
    print("-" * 46)
    for iT, temp in enumerate(T):
        bq = _best_order(results_q, fit_orders, iT)
        bd = _best_order(results_d, fit_orders, iT)
        bq_str = f"order {bq:2d}" if bq is not None else "    ---"
        bd_str = f"order {bd:2d}" if bd is not None else "    ---"
        print(f"{temp:10.1f}  {bq_str:>10}  {bd_str:>10}")
    print("-" * 46)


# ============================================================
# PLOTS
# ============================================================

def plot_fits_at_temperatures(P, results_q, results_d, fit_orders, T, label_prefix):
    """
    Reproduce the standalone script's Plot 1 for representative
    temperatures: scatter data and overlay all polynomial fits.
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(fit_orders)))

    for iT in PLOT_T_INDICES:
        temp = T[iT]
        x = np.asarray(MU_FRAC, dtype=float) * temp
        y = np.asarray(P[:, iT], dtype=float) / temp**4
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        idx = np.argsort(x)
        x, y = x[idx], y[idx]

        scale = np.max(np.abs(x)) if len(x) > 0 else 1.0
        xfit = np.linspace(x.min(), x.max(), 400)
        zfit = xfit / scale

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(x, y, color="black", zorder=5, label="Data")

        for ci, degree in enumerate(fit_orders):
            coeff = results_q[degree]["coeff"][iT]   # use whichever sector
            if coeff is None:
                continue
            Xfit = design_matrix(zfit, degree)
            best = results_q[degree]["best_aicc"][iT]
            lw = 2.5 if best else 1.0
            ls = "-" if best else "--"
            ax.plot(
                xfit, Xfit @ coeff,
                color=colors[ci], lw=lw, ls=ls,
                label=f"Order {degree}" + (" [AICc best]" if best else "")
            )

        ax.set_xlabel(r"$x = \mu T$")
        ax.set_ylabel(r"$P/T^4$")
        ax.set_title(f"{label_prefix} — Even polynomial fits, T = {temp:.1f} MeV")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.25)
        fig.tight_layout()

    return fig


def plot_model_selection(results_q, results_d, fit_orders, T):
    """
    AICc, BIC, and LOOCV RMSE versus polynomial order,
    shown as heatmaps (order × temperature) for both sectors.
    Also produces the mean-over-T line plots from the standalone script.
    """
    degrees = np.array(fit_orders)
    n_T = len(T)

    for label, results in [("Quarks", results_q), ("Sigma", results_d)]:

        # --- Mean line plots (standalone-script style) ---
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, key, ylabel in [
            (axes[0], "aicc",     "AICc (lower is better)"),
            (axes[1], "bic",      "BIC (lower is better)"),
            (axes[2], "loo_rmse", "LOOCV RMSE (lower is better)"),
        ]:
            vals = np.array([
                np.nanmean(results[d][key]) for d in fit_orders
            ], dtype=float)
            finite = np.isfinite(vals)
            if np.any(finite):
                ax.plot(degrees[finite], vals[finite], "o-")
            ax.set_xlabel("Polynomial order")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{label} — mean over T")
            ax.grid(alpha=0.25)
        fig.suptitle(f"Model selection: {label}")
        fig.tight_layout()

        # --- Heatmap: AICc delta from best order at each T ---
        aicc_mat = np.full((len(fit_orders), n_T), np.nan)
        for i, d in enumerate(fit_orders):
            aicc_mat[i] = results[d]["aicc"]

        # Normalise: delta from the column-best.
        col_min = np.nanmin(aicc_mat, axis=0, keepdims=True)
        delta_mat = aicc_mat - col_min

        fig, ax = plt.subplots(figsize=(max(8, n_T // 2), 5))
        im = ax.imshow(
            delta_mat, aspect="auto", origin="lower",
            extent=[T[0], T[-1], fit_orders[0] - 1, fit_orders[-1] + 1],
            cmap="YlOrRd", vmin=0, vmax=10
        )
        plt.colorbar(im, ax=ax, label="ΔAICc from best")
        ax.set_xlabel("T [MeV]")
        ax.set_ylabel("Polynomial order")
        ax.set_yticks(fit_orders)
        ax.set_title(f"{label} — ΔAICc heatmap (white = best order)")
        fig.tight_layout()


def plot_second_derivative_sensitivity(results_q, results_d, fit_orders, T):
    """
    d^2(P/T^4)/dmu^2 at mu=0 versus polynomial order,
    one curve per representative temperature — mirrors
    Plot 3 from the standalone script.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, results, label in [
        (axes[0], results_q, "Quarks"),
        (axes[1], results_d, "Sigma"),
    ]:
        for iT in PLOT_T_INDICES:
            temp = T[iT]
            vals = [results[d]["d2_dmu2"][iT] for d in fit_orders]
            ax.plot(fit_orders, vals, "o-", label=f"T = {temp:.1f} MeV")
        ax.set_xlabel("Polynomial order")
        ax.set_ylabel(r"$d^2(P/T^4)/d\mu^2|_{\mu=0}$")
        ax.set_title(f"Second-derivative sensitivity: {label}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.tight_layout()


def plot_chi2_order_sensitivity(results_q, results_d, fit_orders, T):
    """chi_2 vs T for every fit order — shows sensitivity to model choice."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(fit_orders)))

    for ax, results, label in [
        (axes[0], results_q, "Quarks"),
        (axes[1], results_d, "Sigma"),
    ]:
        for ci, degree in enumerate(fit_orders):
            ax.plot(
                T, results[degree]["chis"][:, 0],
                marker="o", markersize=3,
                color=colors[ci], label=f"Order {degree}"
            )
        ax.set_xlabel("T [MeV]")
        ax.set_ylabel(r"$\chi_2$")
        ax.set_title(rf"$\chi_2$ sensitivity: {label}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()


def plot_3d_pressures(P_q, P_d, T, MU_FRAC_arr, P_q_vac):
    """
    Two 3-D surface plots: P_q/T^4 and P_sigma/T^4 over the (mu, T) grid.
    Axes are anchored at (mu=0, T=T_min, Z=0) so the origin is visible.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    # mu_grid rows = mu values, cols = T values
    mu_grid = np.outer(MU_FRAC_arr, T)           # shape (N_MU, N_T)
    T_grid  = np.outer(np.ones_like(MU_FRAC_arr), T)

    Pq_norm = (P_q - P_q_vac) / T_grid**4
    Pd_norm =  P_d             / T_grid**4

    for title, Z, cmap in [
        (r"$P_q / T^4$", Pq_norm, "viridis"),
        (r"$P_\sigma / T^4$", Pd_norm, "plasma"),
    ]:
        fig = plt.figure(figsize=(10, 7))
        ax  = fig.add_subplot(111, projection="3d")

        # T on x-axis, mu on y-axis
        surf = ax.plot_surface(
            T_grid, mu_grid, Z,
            cmap=cmap, edgecolor="none", alpha=0.88
        )
        ax.plot_wireframe(
            T_grid, mu_grid, Z,
            color="k", linewidth=0.2, alpha=0.25
        )

        # Anchor all axes at their minima so origin is always visible.
        ax.set_xlim(T.min(), T.max())
        ax.set_ylim(0, mu_grid.max())
        ax.set_zlim(0, Z.max() * 1.05)

        # Zero-plane reference lines.
        ax.plot([T.min(), T.max()], [0, 0], [0, 0],
                color="gray", lw=0.8, ls="--")
        ax.plot([T.min(), T.min()], [0, mu_grid.max()], [0, 0],
                color="gray", lw=0.8, ls="--")

        fig.colorbar(surf, ax=ax, shrink=0.45, pad=0.12, label=title)
        ax.set_xlabel("T [MeV]",           labelpad=8)
        ax.set_ylabel(r"$\mu$ [MeV]",      labelpad=8)
        ax.set_zlabel(title,               labelpad=8)
        ax.set_title(title)
        fig.tight_layout()


def best_average_order(results_q, results_d, fit_orders):
    """
    Return the single fit order with the lowest mean AICc averaged
    across both sectors and all temperatures.
    """
    scores = {}
    for degree in fit_orders:
        vals = np.concatenate([
            results_q[degree]["aicc"],
            results_d[degree]["aicc"],
        ])
        finite = vals[np.isfinite(vals)]
        scores[degree] = np.mean(finite) if finite.size else np.inf
    return min(scores, key=scores.__getitem__)


def plot_best_chi(results_q, results_d, fit_orders, T):
    """
    Two-panel figure: chi_2 (left) and chi_4 (right) vs T.
    At each temperature the AICc-best order is chosen independently
    for quarks and the sigma channel; their values and sum are plotted.
    """
    colors = {"q": "tab:blue", "d": "tab:orange", "sum": "black"}

    chi2_q = np.full(len(T), np.nan)
    chi2_d = np.full(len(T), np.nan)
    chi4_q = np.full(len(T), np.nan)
    chi4_d = np.full(len(T), np.nan)

    for iT in range(len(T)):
        bq = _best_order(results_q, fit_orders, iT)
        bd = _best_order(results_d, fit_orders, iT)

        if bq is not None:
            ch = results_q[bq]["chis"][iT]   # shape (degree//2,)
            if len(ch) > 0: chi2_q[iT] = ch[0]
            if len(ch) > 1: chi4_q[iT] = ch[1]

        if bd is not None:
            ch = results_d[bd]["chis"][iT]
            if len(ch) > 0: chi2_d[iT] = ch[0]
            if len(ch) > 1: chi4_d[iT] = ch[1]

    fig, (ax2, ax4) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, yq, yd, n in [(ax2, chi2_q, chi2_d, 2), (ax4, chi4_q, chi4_d, 4)]:
        ax.plot(T, yq,      "-",  color=colors["q"],   lw=1.8, label="Quarks")
        ax.plot(T, yd,      "--", color=colors["d"],   lw=1.8, label="Sigma")
        ax.plot(T, yq + yd, ":",  color=colors["sum"], lw=1.8, label="Total")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlabel("T [MeV]")
        ax.set_ylabel(rf"$\chi_{n}$")
        ax.set_title(rf"$\chi_{n}$ — per-T best order")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)

    fig.tight_layout()


def plot_pressures_and_chis(
    results_q, results_d, fit_orders, T,
    Pq_norm, Pd_norm, Ptotal_norm,
    model_label, args
):
    """
    Pressure + chi_2..chi_8 panels for the single best-average-AICc
    fit order only.  Saves one PNG.
    """
    degree = best_average_order(results_q, results_d, fit_orders)
    colors = {"q": "tab:blue", "d": "tab:orange", "sum": "black"}
    ns = list(range(2, min(degree, PLOT_MAX_ORDER) + 1, 2))

    fig, axes = plt.subplots(
        1, 1 + len(ns),
        figsize=(5 * (1 + len(ns)), 4.5),
        squeeze=False
    )
    axes = axes.ravel()

    ax = axes[0]
    ax.plot(T, Pq_norm,     "-",  color=colors["q"],   label="Quarks")
    ax.plot(T, Pd_norm,     "--", color=colors["d"],   label="Sigma")
    ax.plot(T, Ptotal_norm, ":",  color=colors["sum"], label="Total")
    ax.set(xlabel="T [MeV]", ylabel=r"$P/T^4$", title="Normalized pressure")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    for j, n in enumerate(ns, start=1):
        ax = axes[j]
        idx = n // 2 - 1
        q = results_q[degree]["chis"][:, idx]
        d = results_d[degree]["chis"][:, idx]
        ax.plot(T, q,   "-",  color=colors["q"],   label="Quarks")
        ax.plot(T, d,   "--", color=colors["d"],   label="Sigma")
        ax.plot(T, q+d, ":",  color=colors["sum"], label="Total")
        ax.set(
            xlabel="T [MeV]",
            ylabel=rf"$\chi_{n}$",
            title=rf"$\chi_{n}$, order-{degree} fit"
        )
        ax.axhline(0, color="gray", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"{model_label} + sigma BU | best order {degree} | "
        f"aS={args.aS:g}, gv={args.gv:g}, gd={args.gd:g}"
    )
    fig.tight_layout()
    fname = os.path.join(HERE, f"chi_best_order{degree}.png")
    if args.save_plot:
        fig.savefig(fname, dpi=150)
        print(f"Saved {fname}")
    return degree


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Taylor susceptibilities chi_n = d^n(P/T^4)/d(mu/T)^n at mu = 0 from\n"
            "even-polynomial fits of quark and sigma-meson pressures in mu.\n\n"
            "Grid (module constants, not CLI): T in TRANGE (10, 25 points in\n"
            "[180, 270), 270 MeV), quark mu = x*T with x in MU_FRAC =\n"
            "linspace(0, 1, 10). Gap solutions by torch_thermo_diquark.\n"
            "solve_point_continuation; the mean-field pressure is -Omega (vacuum\n"
            "subtracted using T = 1 MeV, mu = 0) and the fluctuation pressure is\n"
            "torch_thermo_diquark.Sigma_pressure, the sigma-meson channel ('_sigma'\n"
            "in all outputs; internally the '_d' arrays) (device auto: cuda > mps > cpu,\n"
            "N_p=584, N_k=90, dz=0.5). The run aborts if a gap residual exceeds\n"
            "MeanField_Potential.SOLVER_TOL.\n\n"
            "For each T, P/T^4 is fitted with even polynomials of order 2..--order;\n"
            "AICc/BIC/LOOCV pick the best order (per T, and on average).\n\n"
            "Writes into the scripts directory:\n"
            "  chi_best_order<N>.png        P/T^4 and chi_2..chi_8 at best average order (--save-plot)\n"
            "  pressure_grid.csv            T, mu, Pq/T^4, Psigma/T^4 on the full grid\n"
            "  chi_best_per_T.csv           per-T AICc-best order and chi_2..chi_8\n"
            "  chi_best_avg_order<N>.csv    pressures, chi_n +- err and fit metrics\n"
            "and opens the 3-D pressure and chi_2/chi_4 figures. Units: MeV, P in MeV^4."
        ),
        epilog=(
            "examples:\n"
            "  python chi_fit_study.py\n"
            "  python chi_fit_study.py --no-polyakov --order 8\n"
            "  python chi_fit_study.py --aS 6 --gv 0.5 --gd 0.75 --order 12\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )
    ap.add_argument(
        "--polyakov",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="PNJL mean field (--polyakov, T0 = 270 MeV) or NJL with "
             "l=lbar=1 (--no-polyakov)."
    )
    ap.add_argument("--aS",   type=float, default=5.0, metavar="STATE",
                    help="Parameter-set / form-factor index: selects (Lambda, "
                         "Gs, m0) from MeanField_Potential.variable_map "
                         "(0,2,3,4,5,6) and the form factor (aV=aD=5 fixed).")
    ap.add_argument("--gv",   type=float, default=1e-6,
                    help="Vector coupling ratio Gv/Gs.")
    ap.add_argument("--gd",   type=float, default=1e-6,
                    help="Diquark coupling ratio Gd/Gs. Passed to the solver "
                         "but enters neither the (non-superconducting) gap "
                         "equations nor Sigma_pressure (which uses Gs); in "
                         "practice only shown in the plot title.")
    ap.add_argument(
        "--order",
        type=int,
        choices=FIT_ORDERS,
        default=18,
        help="Highest even polynomial order to fit (orders 2..ORDER are "
             "compared). With the 10 mu points of MU_FRAC, orders 16 and 18 "
             "leave n-k-1 <= 0, so their AICc is NaN and they never win the "
             "AICc selection (BIC/LOOCV are still reported)."
    )
    ap.add_argument("--save-plot", action="store_true",
                    help="also write chi_best_order<N>.png to the scripts "
                         "dir (off by default: figures are only shown)")
    args = ap.parse_args()

    fit_orders = [o for o in FIT_ORDERS if o <= args.order]
    n_T, n_mu = len(TRANGE), len(MU_FRAC)
    model = "PNJL" if args.polyakov else "NJL"
    start = time.perf_counter()

    P_q = np.zeros((n_mu, n_T))
    P_d = np.zeros((n_mu, n_T))   # sigma-meson pressure (Sigma_pressure)

    # --------------------------------------------------------
    # Vacuum reference
    # --------------------------------------------------------
    _, sol = thermo.solve_point_continuation(
        1.0, 0.0, aS=args.aS, gv=args.gv, gd=args.gd,
        warm_start=None, warm_mu=0.0, polyakov=args.polyakov
    )
    P_q_vac = float(np.real(
        -mf.Potential_PNJL(sol, 1.0, 0.0, 270)
        if args.polyakov
        else -mf.Potential_NJL(sol[2:], 1.0, 0.0)
    ))
    print(f"Model: {model} | P_vac={P_q_vac:.5e}")
    print(f"MU_FRAC={MU_FRAC}")
    print(f"Fit orders={fit_orders}")
    print(f"Device={DEVICE}")

    # --------------------------------------------------------
    # Thermodynamic scan
    # --------------------------------------------------------
    for iT, temp in enumerate(TRANGE):
        warm, warm_mu = None, 0.0
        t0 = time.perf_counter()

        for im, x in enumerate(MU_FRAC):
            mu = x * temp

            point, warm = thermo.solve_point_continuation(
                temp, mu, aS=args.aS, gv=args.gv, gd=args.gd,
                warm_start=warm, warm_mu=warm_mu,
                polyakov=args.polyakov
            )
            warm_mu, sol = mu, warm

            if args.polyakov:
                residuals = [
                    mf.m_constraint_PNJL(sol, temp, mu),
                    mf.mu_star_constraint_PNJL(sol, temp, mu),
                    mf.l_constraint_PNJL(sol, temp, mu),
                    mf.lbar_constraint_PNJL(sol, temp, mu)
                ]
                P_q[im, iT] = -mf.Potential_PNJL(sol, temp, mu, 270)
            else:
                residuals = [
                    mf.m_constraint_NJL(sol[2:], temp, mu),
                    mf.mu_star_constraint_NJL(sol[2:], temp, mu)
                ]
                P_q[im, iT] = -mf.Potential_NJL(sol[2:], temp, mu)

            res = np.linalg.norm(residuals)
            if res >= mf.SOLVER_TOL:
                raise RuntimeError(
                    f"Unconverged T={temp:g}, mu/T={x:g}, "
                    f"residual={res:.2e}"
                )

            P_d[im, iT] = thermo.Sigma_pressure(point, **DIQ_KW).real

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        print(
            f"T={temp:6.1f} MeV | {elapsed:.1f}s | "
            f"ETA {elapsed*(n_T-iT-1)/60:.1f} min",
            flush=True
        )

    # --------------------------------------------------------
    # Normalised pressures at mu=0
    # --------------------------------------------------------
    T = np.asarray(TRANGE, dtype=float)
    Pq,  Pd  = P_q[0, :], P_d[0, :]
    Pq_norm      = (Pq - P_q_vac) / T**4
    Pd_norm      = Pd / T**4
    Ptotal_norm  = Pq_norm + Pd_norm

    # --------------------------------------------------------
    # Fitting
    # --------------------------------------------------------
    print("\nFitting quark pressures...")
    rq = fit_chis(P_q, fit_orders)
    print("Fitting sigma pressures...")
    rd = fit_chis(P_d, fit_orders)

    # --------------------------------------------------------
    # Diagnostics — one compact table, nothing else
    # --------------------------------------------------------
    print_best_order_summary(rq, rd, fit_orders, T)

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    # 1. 3-D surfaces of P_q/T^4 and P_sigma/T^4.
    plot_3d_pressures(P_q, P_d, T, MU_FRAC, P_q_vac)

    # 2. chi_2 and chi_4 from per-T AICc-best order.
    plot_best_chi(rq, rd, fit_orders, T)

    # 3. Pressure + chi panels — best average order only, saves one PNG.
    best_deg = plot_pressures_and_chis(
        rq, rd, fit_orders, T,
        Pq_norm, Pd_norm, Ptotal_norm,
        model, args
    )
    print(f"  (Best average order: {best_deg})")

    # --------------------------------------------------------
    # Save pressure grid CSV: T, mu, P_q/T^4, P_sigma/T^4
    # One row per (T, mu) pair — full grid, not just mu=0.
    # --------------------------------------------------------
    rows = []
    for iT, temp in enumerate(T):
        for im, xf in enumerate(MU_FRAC):
            mu = xf * temp
            pq_n = (P_q[im, iT] - P_q_vac) / temp**4
            pd_n =  P_d[im, iT]             / temp**4
            rows.append((temp, mu, pq_n, pd_n))

    rows = np.array(rows)
    pressure_csv = os.path.join(HERE, "pressure_grid.csv")
    np.savetxt(
        pressure_csv, rows,
        delimiter=",",
        header="T,mu,Pq_over_T4,Psigma_over_T4",
        comments="#", fmt="%.10e"
    )
    print(f"Saved {pressure_csv}")

    # --------------------------------------------------------
    # Save NPZ
    # --------------------------------------------------------
    data = {
        "TRANGE":   T,
        "MU_FRAC":  MU_FRAC,
        "FIT_ORDERS": np.asarray(fit_orders),
        "P_q":      P_q,
        "P_sigma":  P_d,
        "P_q_vac":  P_q_vac,
    }
    for degree in fit_orders:
        for sector, results in [("q", rq), ("sigma", rd)]:
            for key in [
                "chis", "errs", "rmse", "r2",
                "aicc", "bic", "loo_rmse", "rank",
                "d2_dx2", "d2_dmu2",
            ]:
                data[f"{key}_{sector}_{degree}"] = results[degree][key]

    npz_path = os.path.join(HERE, "chi_fit_study.npz")

    # --------------------------------------------------------
    # Save CSV 1: per-T best-order chi values
    # At each temperature the AICc-winning order for quarks and
    # sigma may differ; we pick each sector's own best order.
    # Columns: T, best_order_q, best_order_sigma, chi2_q, chi2_sigma, chi2_total, ...
    # The highest chi_n included is whichever best order is larger.
    # --------------------------------------------------------
    max_chi_n = 8   # cap at chi_8 for readability; raise if needed

    best_csv_rows = []
    for iT, temp in enumerate(T):
        bq = _best_order(rq, fit_orders, iT)
        bd = _best_order(rd, fit_orders, iT)
        if bq is None:
            bq = fit_orders[0]
        if bd is None:
            bd = fit_orders[0]

        row = [temp, bq, bd]
        for n in range(2, max_chi_n + 1, 2):
            j = n // 2 - 1
            cq = rq[bq]["chis"][iT, j] if j < rq[bq]["chis"].shape[1] else np.nan
            cd = rd[bd]["chis"][iT, j] if j < rd[bd]["chis"].shape[1] else np.nan
            row += [cq, cd, cq + cd if np.isfinite(cq) and np.isfinite(cd) else np.nan]
        best_csv_rows.append(row)

    chi_headers = ["T", "best_order_q", "best_order_sigma"]
    for n in range(2, max_chi_n + 1, 2):
        chi_headers += [f"chi{n}_q", f"chi{n}_sigma", f"chi{n}_total"]

    best_chi_csv = os.path.join(HERE, "chi_best_per_T.csv")
    np.savetxt(
        best_chi_csv, np.array(best_csv_rows),
        delimiter=",", header=",".join(chi_headers),
        comments="", fmt="%.10e"
    )
    print(f"Saved {best_chi_csv}")

    # --------------------------------------------------------
    # Save CSV 2: fixed best-average order (full chi table)
    # --------------------------------------------------------
    columns = [T, Pq, Pd, Pq + Pd, Pq_norm, Pd_norm, Ptotal_norm]
    headers = [
        "T", "P_q", "P_sigma", "P_total",
        "Pq_over_T4", "Psigma_over_T4", "Ptotal_over_T4"
    ]
    for j, n in enumerate(range(2, best_deg + 1, 2)):
        q, d = rq[best_deg], rd[best_deg]
        columns.extend([
            q["chis"][:, j], q["errs"][:, j],
            d["chis"][:, j], d["errs"][:, j],
            q["chis"][:, j] + d["chis"][:, j],
        ])
        headers.extend([
            f"chi{n}_q", f"err_chi{n}_q",
            f"chi{n}_sigma", f"err_chi{n}_sigma",
            f"chi{n}_total",
        ])
    for sector, res in [("q", rq), ("sigma", rd)]:
        for metric in ["rmse", "r2", "aicc", "bic", "loo_rmse", "d2_dmu2"]:
            columns.append(res[best_deg][metric])
            headers.append(f"{metric}_{sector}")

    avg_csv = os.path.join(HERE, f"chi_best_avg_order{best_deg}.csv")
    np.savetxt(
        avg_csv, np.column_stack(columns),
        delimiter=",", header=",".join(headers),
        comments="", fmt="%.10e"
    )
    print(f"Saved {avg_csv}")

    plt.show()
    print(f"\nTotal runtime: {(time.perf_counter()-start)/60:.1f} min")


if __name__ == "__main__":
    main()