#!/usr/bin/env python
"""chi2, chi4, chi6 from quarks and diquarks via the Taylor-fit method.

Method copied from TMQGP_dev/Release/release_plots/PT_chiT_mu=0.ipynb:
scan x = mu_B/T over mu_frac = 0..4 (18 points, mu_q = x*T/3), then fit

    dP/T^4 = chi2 x^2/2 + chi4 x^4/24 + chi6 x^6/720 + chi8 x^8/40320

with scipy curve_fit (chi8 absorbs the tail; chi2/4/6 are reported).

Sectors:
    quark   : P_q = -Omega_PNJL(gap solution)  (mean-field + Polyakov)
    diquark : torch Beth-Uhlenbeck pipeline (no Landau damping)

Run in the `torch` conda env. Results: chi_fit_study.{csv,npz,png}.
"""

import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import nonlocal_phaseshift as nl  # noqa: E402
import torch_thermo_diquark as thermo  # noqa: E402

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

MU_FRAC = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1., 1.25, 1.5, 1.75,
                    2., 2.25, 2.5, 2.75, 3., 3.25, 3.5, 3.75, 4.])
TRANGE = np.arange(150.0, 401.0, 20.0)
# diquark quadrature: converged-enough for relative dP (see convergence_study)
DIQ_KW = dict(device=DEVICE, N_p=768, dz_deposit=0.5)


def func_fit(x, chi2, chi4, chi6, chi8):
    return chi2 * x**2 / 2 + chi4 * x**4 / 24 + chi6 * x**6 / 720 + chi8 * x**8 / 40320


def main():
    n_T, n_mu = len(TRANGE), len(MU_FRAC)
    P_q = np.zeros((n_mu, n_T))
    P_d = np.zeros((n_mu, n_T))

    for i_T, T in enumerate(TRANGE):
        warm = None
        t0 = time.perf_counter()
        for i_mu, x in enumerate(MU_FRAC):
            mu_q = x * T / 3.0  # x = mu_B/T, mu_B = 3 mu_q
            point, warm = thermo.solve_point(T, mu_q, warm_start=warm)
            sol = warm
            P_q[i_mu, i_T] = -nl.Potential_PNJL(sol, T, mu_q, 270.0)
            P_d[i_mu, i_T] = thermo.diquark_pressure(point, **DIQ_KW).real
        print(f"T={T:5.1f}: mu scan done  [{time.perf_counter()-t0:.1f}s]", flush=True)

    # ---- Taylor fits per T, per sector (same as the reference notebook) ----
    def fit_chis(P_arr):
        chis = np.full((n_T, 4), np.nan)
        dchis = np.full((n_T, 4), np.nan)
        for i_T, T in enumerate(TRANGE):
            dP = (P_arr[:, i_T] - P_arr[0, i_T]) / T**4
            try:
                popt, pcov = curve_fit(func_fit, MU_FRAC, dP)
                chis[i_T] = popt
                dchis[i_T] = np.sqrt(np.maximum(0, np.diag(pcov)))
            except Exception as e:
                print(f"  fit failed T={T}: {e}")
        return chis, dchis

    chis_q, dchis_q = fit_chis(P_q)
    chis_d, dchis_d = fit_chis(P_d)

    np.savez(os.path.join(HERE, "chi_fit_study.npz"),
             Trange=TRANGE, mu_frac=MU_FRAC, P_q=P_q, P_d=P_d,
             chis_q=chis_q, dchis_q=dchis_q, chis_d=chis_d, dchis_d=dchis_d)

    hdr = "T," + ",".join(f"{s}_{n}" for s in ("q", "diq") for n in (2, 4, 6, 8))
    np.savetxt(os.path.join(HERE, "chi_fit_study.csv"),
               np.column_stack([TRANGE, chis_q, chis_d]),
               delimiter=",", header=hdr, comments="")

    # ---- Plot chi2, chi4, chi6 for both sectors ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ic, n in enumerate((2, 4, 6)):
        ax = axes[ic]
        ax.errorbar(TRANGE, chis_q[:, ic], yerr=dchis_q[:, ic], fmt='o-',
                    color='tab:blue', label='quarks', capsize=2)
        ax.errorbar(TRANGE, chis_d[:, ic], yerr=dchis_d[:, ic], fmt='s-',
                    color='tab:red', label='diquarks', capsize=2)
        ax.plot(TRANGE, chis_q[:, ic] + chis_d[:, ic], 'k--', lw=1,
                label='sum')
        ax.set_xlabel("T [MeV]")
        ax.set_title(rf"$\chi_{n}$")
        ax.axhline(0, color='gray', lw=0.5)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(r"Baryon-number susceptibilities from Taylor fit of "
                 r"$\Delta P/T^4$ in $x=\mu_B/T$ (non-local PNJL, no Landau damping)")
    fig.tight_layout()
    out = os.path.join(HERE, "chi_fit_study.png")
    fig.savefig(out, dpi=150)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
