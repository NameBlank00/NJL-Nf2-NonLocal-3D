#!/usr/bin/env python
"""Isolated diquark-pressure scan.

Solves the SU(2) NJL gap equations (ported from ipy/PNJL.ipynb, cells 1-2)
and computes the Beth-Uhlenbeck diquark pressure via the compiled
SU2Diquark module for a list of temperatures.

Usage (conda env dev2):
    python scripts/diquark_pressure_scan.py --T 200            # debug, single T
    python scripts/diquark_pressure_scan.py                    # full scan 150..400 MeV
"""

import argparse
import os
import sys
import time
from math import sqrt, pi, log, exp

import numpy as np
import scipy.integrate
import scipy.optimize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
import SU2Diquark  # noqa: E402

# ----------------------------------------------------------------------------
# Model constants (PNJL.ipynb cell 1)
# ----------------------------------------------------------------------------
Nc = 3.0
Nf = 2.0
m0 = 5.5              # bare quark mass [MeV]
Gs = 5.04e-6          # scalar coupling [MeV^-2]
Gv = 1 * Gs           # overridden by CLI
Gd = 1 * Gs           # overridden by CLI
Lamba_CutOff = 651    # 3-momentum cutoff [MeV]
ND_Integral_Bound = np.inf


def Ep(p, m):
    return sqrt(m**2 + p**2)


def epsilonpm(p, m, mu_star, s):
    if s == 1:
        return Ep(p, m) + mu_star
    if s == -1:
        return Ep(p, m) - mu_star


def Epm(p, m, mu_star, Delta, s):
    return sqrt(epsilonpm(p, m, mu_star, s)**2 + Delta**2 + 1e-9)


def n(E, T):
    if T == 0:
        return np.heaviside(-E, 0.5)
    else:
        try:
            a = exp(-E / T) / (1 + exp(-E / T))
            return a
        except Exception:
            return 1 / (1 + exp(E / T))


def Potential(x, T, mu):
    m, mu_star, Delta = x

    C = (m - m0)**2 / (4 * Gs)
    C += -(mu_star - mu)**2 / (4 * Gv)
    C += Delta**2 / (4 * Gd)

    Q = scipy.integrate.quad(lambda p: p**2 * Epm(p, m, mu_star, Delta, 1), 1e-8, Lamba_CutOff, limit=200000)[0]
    Q += scipy.integrate.quad(lambda p: p**2 * Epm(p, m, mu_star, Delta, -1), 1e-8, Lamba_CutOff, limit=200000)[0]
    Q += scipy.integrate.quad(lambda p: p**2 * Ep(p, m), 0, Lamba_CutOff, limit=200000)[0]

    if T == 0:
        Q += scipy.integrate.quad(lambda p: p**2 * -2 * Epm(p, m, mu_star, Delta, 1) * np.heaviside(-Epm(p, m, mu_star, Delta, 1), 0.5), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * -2 * Epm(p, m, mu_star, Delta, -1) * np.heaviside(-Epm(p, m, mu_star, Delta, -1), 0.5), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * -epsilonpm(p, m, mu_star, 1) * np.heaviside(-epsilonpm(p, m, mu_star, 1), 0.5), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * -epsilonpm(p, m, mu_star, -1) * np.heaviside(-epsilonpm(p, m, mu_star, -1), 0.5), 1e-8, ND_Integral_Bound, limit=200000)[0]
    else:
        Q += scipy.integrate.quad(lambda p: p**2 * 2 * T * log(1 + np.exp(-Epm(p, m, mu_star, Delta, 1) / T)), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * 2 * T * log(1 + np.exp(-Epm(p, m, mu_star, Delta, -1) / T)), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * T * log(1 + np.exp(-epsilonpm(p, m, mu_star, 1) / T)), 1e-8, ND_Integral_Bound, limit=200000)[0]
        Q += scipy.integrate.quad(lambda p: p**2 * T * log(1 + np.exp(-epsilonpm(p, m, mu_star, -1) / T)), 1e-8, ND_Integral_Bound, limit=200000)[0]

    return C - 2 * Nf * (4 * pi / ((2 * pi)**3)) * Q


# ----------------------------------------------------------------------------
# Gap-equation constraints (PNJL.ipynb cell 2)
# ----------------------------------------------------------------------------
def m_constraint(x, T, mu):
    m, mu_star, Delta = x
    C = scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, Lamba_CutOff, limit=20000)[0]
    C += scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, Lamba_CutOff, limit=20000)[0]
    C += scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)), 1e-8, Lamba_CutOff, limit=20000)[0]

    if T == 0:
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, -1), 0.5) * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, 1), 0.5) * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * np.heaviside(-epsilonpm(p, m, mu_star, 1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * np.heaviside(-epsilonpm(p, m, mu_star, -1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
    else:
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * 2 * n(Epm(p, m, mu_star, Delta, -1), T) * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * 2 * n(Epm(p, m, mu_star, Delta, 1), T) * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * n(epsilonpm(p, m, mu_star, 1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Ep(p, m)) * n(epsilonpm(p, m, mu_star, -1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]
    return m - m0 - 4 * Nf * Gs * m / ((2 * pi)**3) * 4 * pi * C


def mu_star_constraint(x, T, mu):
    m, mu_star, Delta = x
    C = scipy.integrate.quad(lambda p: p**2 * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, Lamba_CutOff, limit=20000)[0]
    C += -scipy.integrate.quad(lambda p: p**2 * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, Lamba_CutOff, limit=20000)[0]

    if T == 0:
        C += -scipy.integrate.quad(lambda p: p**2 * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, 1), 0.5) * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += +scipy.integrate.quad(lambda p: p**2 * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, -1), 0.5) * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += scipy.integrate.quad(lambda p: p**2 * np.heaviside(-epsilonpm(p, m, mu_star, -1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * np.heaviside(-epsilonpm(p, m, mu_star, +1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
    else:
        C += -scipy.integrate.quad(lambda p: p**2 * 2 * n(Epm(p, m, mu_star, Delta, 1), T) * epsilonpm(p, m, mu_star, 1) / Epm(p, m, mu_star, Delta, 1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += +scipy.integrate.quad(lambda p: p**2 * 2 * n(Epm(p, m, mu_star, Delta, -1), T) * epsilonpm(p, m, mu_star, -1) / Epm(p, m, mu_star, Delta, -1), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += scipy.integrate.quad(lambda p: p**2 * n(epsilonpm(p, m, mu_star, -1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * n(epsilonpm(p, m, mu_star, +1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]

    return mu - mu_star - 4 * Nf * Gv / ((2 * pi)**3) * 4 * pi * C


def Delta_constraint(x, T, mu):
    m, mu_star, Delta = x
    C = scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, -1)), 1e-8, Lamba_CutOff, limit=20000)[0]
    C += scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, 1)), 1e-8, Lamba_CutOff, limit=20000)[0]

    if T == 0:
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, -1)) * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, -1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, 1)) * 2 * np.heaviside(-Epm(p, m, mu_star, Delta, 1), 0.5), 1e-8, ND_Integral_Bound, limit=20000)[0]
    else:
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, -1)) * 2 * n(Epm(p, m, mu_star, Delta, -1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]
        C += -scipy.integrate.quad(lambda p: p**2 * (1 / Epm(p, m, mu_star, Delta, 1)) * 2 * n(Epm(p, m, mu_star, Delta, 1), T), 1e-8, ND_Integral_Bound, limit=20000)[0]
    return Delta - 4 * Nf * Gd * Delta / ((2 * pi)**3) * 4 * pi * C


def Pot_Sol(T, mu):
    constraints = [{'type': 'eq', 'fun': lambda x: Delta_constraint(x, T, mu)},
                   {'type': 'eq', 'fun': lambda x: mu_star_constraint(x, T, mu)},
                   {'type': 'eq', 'fun': lambda x: m_constraint(x, T, mu)}]
    bnds = [(0, 400), (0, 1000), (0, 800)]
    l = lambda s: Potential(s, T, mu)
    return scipy.optimize.minimize(l, [300, mu, 200], bounds=bnds, constraints=constraints, tol=1e-9)


# ----------------------------------------------------------------------------
# Scan driver
# ----------------------------------------------------------------------------
def main():
    global Gd, Gv

    ap = argparse.ArgumentParser(description="Diquark pressure vs temperature (SU(2) NJL)")
    ap.add_argument("--T", type=float, nargs="+", default=[150, 200, 250, 300, 350, 400],
                    help="temperatures in MeV")
    ap.add_argument("--mu", type=float, default=0.0, help="quark chemical potential in MeV")
    ap.add_argument("--gd", type=float, default=1.0, help="Gd in units of Gs")
    ap.add_argument("--gv", type=float, default=1.0, help="Gv in units of Gs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "diquark_pressure"),
                    help="output prefix for CSV/PNG")
    ap.add_argument("--no-plot", action="store_true", help="skip PNG output")
    args = ap.parse_args()

    Gd = args.gd * Gs
    Gv = args.gv * Gs

    print(f"# Gs={Gs:g}  Gd={args.gd:g}*Gs  Gv={args.gv:g}*Gs  mu={args.mu:g} MeV  Lambda={Lamba_CutOff} MeV")

    t0 = time.perf_counter()
    x0 = Pot_Sol(0, 0).x.astype(float)
    t_vac = time.perf_counter() - t0
    print(f"# vacuum solution: m0*={x0[0]:.3f}  mu*={x0[1]:.3f}  Delta={x0[2]:.3f}  ({t_vac:.1f}s)")

    rows = []
    for T in args.T:
        T = float(T)
        t1 = time.perf_counter()
        x = Pot_Sol(T, args.mu).x.astype(float)
        t_gap = time.perf_counter() - t1

        t2 = time.perf_counter()
        P = SU2Diquark.pressure_diquark(Gd, T, args.mu, x[0], x[1], x[2],
                                        x0[0], x0[1], x0[2], 1)
        t_press = time.perf_counter() - t2

        rows.append((T, x[0], x[1], x[2], P, P / T**4, t_gap, t_press))
        print(f"T={T:6.1f}  m={x[0]:8.3f}  mu*={x[1]:8.3f}  Delta={x[2]:8.3f}  "
              f"P={P:.8e}  P/T^4={P / T**4:.6f}  [gap {t_gap:.1f}s, pressure {t_press:.1f}s]")

    csv_path = args.out + ".csv"
    header = "T,m,mu_star,Delta,P_diquark,P_over_T4,t_gap,t_pressure"
    np.savetxt(csv_path, np.array(rows), delimiter=",", header=header, comments="")
    print(f"# wrote {csv_path}")

    if not args.no_plot and len(rows) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arr = np.array(rows)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(arr[:, 0], arr[:, 5], "o-")
        ax.set_xlabel("T [MeV]")
        ax.set_ylabel(r"$P_{\rm diquark}/T^4$")
        ax.set_title(rf"Diquark pressure, $\mu$={args.mu:g} MeV, $G_d$={args.gd:g}$G_s$")
        fig.tight_layout()
        fig.savefig(args.out + ".png", dpi=150)
        print(f"# wrote {args.out}.png")


if __name__ == "__main__":
    main()
