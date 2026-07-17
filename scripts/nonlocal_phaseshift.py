#!/usr/bin/env python
"""Non-local NJL diquark phase shift, reproducing SU2-NJL/ipy/Non-Local.ipynb.

Pipeline (ported from that notebook, cells 2-7 + 25):
  1. PNJL gap equations with non-local form factors -> x = (l, lbar, sigma, omega)
  2. Polyakov-loop cubic roots -> complex fugacities (y1, y2, y3)
  3. SU2Diquark.integrate_and_export_Diquark_Test (ported C++):
     ImPi(z,q) -> Kramers-Kronig ReKK -> phase shift phi(z,q), CSV export.

Usage (conda env dev2):
    python scripts/nonlocal_phaseshift.py --T 180 --mu 0 --qmax 1000
"""

import argparse
import cmath
import os
import sys
import time
from math import sqrt, pi, log, exp

import numpy as np
import scipy.integrate
from scipy.optimize import fsolve

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
# NOTE: SU2Diquark (SWIG, built against the dev2 Python) is imported lazily in
# main() — importing it under a different Python (e.g. the torch env) crashes
# the interpreter, and the gap solver / roots here don't need it.

# ----------------------------------------------------------------------------
# Parameter sets (notebook cell 2): state -> (Lambda, Gs, m0)
# ----------------------------------------------------------------------------
variable_map = {
    "0": (629.5, 2.17 / (629.5)**2, 5.28),
    "2": (649.2, 2.36 / (649.2)**2, 4.71),
    "3": (666.5, 2.49 / (666.5)**2, 4.09),
    "4": (685.8, 2.59 / (685.8)**2, 3.25),
    "5": (703.442, 2.57512 / (703.442)**2, 2.36668),
    "6": (891.044, 3.88079 / (891.044)**2, 2.18),
}

Nc = 3.0
Nf = 2.0
ND_Integral_Bound = np.inf
DivergentCutOff = np.inf

# set in main() from CLI
Lamba_CutOff = Gs = m0 = Gv = Gd = None


def G(p):
    a = 2
    return 1 / (1 + (p / Lamba_CutOff)**(2 * a))


def V(p):
    a = 2
    return 1 / (1 + (p / Lamba_CutOff)**(2 * a))


def M(p, o):
    return m0 + o * G(p)


def Mu(p, mu, w):
    return mu - w * V(p)


def Ep(p, o):
    return sqrt(p**2 + M(p, o)**2)


def n(E, T):
    if T == 0:
        return np.heaviside(-E, 0.5)
    else:
        try:
            a = exp(-E / T) / (1 + exp(-E / T))
            return a
        except Exception:
            return 1 / (1 + exp(E / T))


def zp(p, T, mu, o, l, lbar):
    y = np.exp(-(Ep(p, o) - mu) / T)
    return 1 + 3 * l * y + 3 * lbar * y**2 + y**3


def zm(p, T, mu, o, l, lbar):
    return zp(p, T, -mu, o, lbar, l)


def fp(p, T, mu, o, l, lbar):
    y = np.exp(-(Ep(p, o) - mu) / T)
    return ((l + 2 * lbar * y) * y + y**3) / zp(p, T, mu, o, l, lbar)


def fm(p, T, mu, o, l, lbar):
    return fp(p, T, -mu, o, lbar, l)


def a1(T, T0):
    return 3.51 - 2.47 * (T0 / T) + 15.22 * (T0 / T)**2


def b1(T, T0):
    return -1.75 * (T0 / T)**3


# ----------------------------------------------------------------------------
# PNJL gap-equation constraints (notebook cell 4)
# ----------------------------------------------------------------------------
def m_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = x
    C = scipy.integrate.quad(lambda p: p**2 * (M(p, o) / Ep(p, o)) * G(p), 1e-9, DivergentCutOff, limit=20000)[0]
    C += -scipy.integrate.quad(lambda p: p**2 * (M(p, o) / Ep(p, o)) * G(p) * (fp(p, T, Mu(p, mu, w), o, l, lbar) + fm(p, T, Mu(p, mu, w), o, l, lbar)), 1e-9, ND_Integral_Bound, limit=20000)[0]
    return o - 4 * Nf * Nc * Gs / ((2 * pi)**3) * 4 * pi * C


def mu_star_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = x
    C = scipy.integrate.quad(lambda p: p**2 * V(p) * (fp(p, T, Mu(p, mu, w), o, l, lbar) - fm(p, T, Mu(p, mu, w), o, l, lbar)), 1e-8, ND_Integral_Bound, limit=20000)[0]
    return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


def l_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = x
    C = scipy.integrate.quad(lambda p: p**2 * (3 * np.exp(-(Ep(p, o) - Mu(p, mu, w)) / T) / zp(p, T, Mu(p, mu, w), o, l, lbar)), 1e-9, ND_Integral_Bound, limit=20000)[0]
    C += scipy.integrate.quad(lambda p: p**2 * (3 * np.exp(-2 * (Ep(p, o) + Mu(p, mu, w)) / T) / zm(p, T, Mu(p, mu, w), o, l, lbar)), 1e-9, ND_Integral_Bound, limit=20000)[0]
    return T**4 * (-(1 / 2) * a1(T, T0) * lbar + b1(T, T0) * (-6 * lbar + 12 * l**2 - 6 * l * lbar**2) / (1 - 6 * lbar * l + 4 * (lbar**3 + l**3) - 3 * (lbar * l)**2)) - 2 * Nf * T / ((2 * pi)**3) * 4 * pi * C


def lbar_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = x
    C = scipy.integrate.quad(lambda p: p**2 * (3 * np.exp(-(Ep(p, o) + Mu(p, mu, w)) / T) / zm(p, T, Mu(p, mu, w), o, l, lbar)), 1e-9, ND_Integral_Bound, limit=20000)[0]
    C += scipy.integrate.quad(lambda p: p**2 * (3 * np.exp(-2 * (Ep(p, o) - Mu(p, mu, w)) / T) / zp(p, T, Mu(p, mu, w), o, l, lbar)), 1e-9, ND_Integral_Bound, limit=20000)[0]
    return T**4 * (-(1 / 2) * a1(T, T0) * l + b1(T, T0) * (-6 * l + 12 * lbar**2 - 6 * lbar * l**2) / (1 - 6 * lbar * l + 4 * (lbar**3 + l**3) - 3 * (lbar * l)**2)) - 2 * Nf * T / ((2 * pi)**3) * 4 * pi * C


def Potential_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = x

    U = -(1 / 2) * a1(T, T0) * lbar * l + b1(T, T0) * log(1 - 6 * lbar * l + 4 * (lbar**3 + l**3) - 3 * (lbar * l)**2)

    C = o**2 / (4 * Gs)
    C += -w**2 / (4 * Gv)

    Q = 3 * scipy.integrate.quad(lambda p: p**2 * o * G(p) * (2 * m0 + o * G(p)) / (Ep(p, o) + sqrt(p**2 + m0**2)), 1e-8, DivergentCutOff, limit=200000)[0]
    Q += T * scipy.integrate.quad(lambda p: p**2 * (np.log(zp(p, T, Mu(p, mu, w), o, l, lbar)) + np.log(zm(p, T, Mu(p, mu, w), o, l, lbar))), 1e-8, ND_Integral_Bound, limit=200000)[0]

    return T**4 * U + C - 2 * Nf * (4 * pi / ((2 * pi)**3)) * Q


# ----------------------------------------------------------------------------
# Gap solver (notebook cell 7)
# ----------------------------------------------------------------------------
def Pot_Sol(T, mu, T0, warm_start=None):
    def system(x):
        return [
            m_constraint_PNJL(x, T, mu, T0),
            mu_star_constraint_PNJL(x, T, mu, T0),
            l_constraint_PNJL(x, T, mu, T0),
            lbar_constraint_PNJL(x, T, mu, T0),
        ]

    # Warm start (e.g. previous T point in a scan): if it converges, take it
    # directly and skip the two cold guesses + potential comparison.
    if warm_start is not None:
        sol, info, ier, msg = fsolve(system, np.asarray(warm_start, dtype=float),
                                     xtol=1e-16, maxfev=50000, full_output=True)
        sol[0] = np.clip(sol[0], 0, 1)
        sol[1] = np.clip(sol[1], 0, 1)
        sol[2] = np.clip(sol[2], -m0, 350)
        sol[3] = np.clip(sol[3], 0, mu + 0.1)
        if np.linalg.norm(system(sol)) < 1e-6:
            return sol

    guesses = [
        [0.99, 0.99, 10, mu],   # low sigma -> restored
        [0, 0, 300, 0],         # high sigma -> broken
    ]

    solutions, residuals, potentials = [], [], []

    for i, guess in enumerate(guesses):
        sol, info, ier, msg = fsolve(system, guess, xtol=1e-16, maxfev=50000, full_output=True)
        sol[0] = np.clip(sol[0], 0, 1)
        sol[1] = np.clip(sol[1], 0, 1)
        sol[2] = np.clip(sol[2], -m0, 350)
        sol[3] = np.clip(sol[3], 0, mu + 0.1)

        res = np.linalg.norm(system(sol))
        omega = Potential_PNJL(sol, T, mu, T0)
        print(f"  guess {i+1}: residual={res:.3e}  Omega={omega:.6f}  x={sol}")

        solutions.append(sol)
        residuals.append(res)
        potentials.append(omega)

    converged = [i for i, r in enumerate(residuals) if r < 1e-6]

    if len(converged) == 0:
        best_idx = int(np.argmin(residuals))
        print("  no exact convergence; returning best approximate solution")
        return solutions[best_idx]
    if len(converged) == 1:
        return solutions[converged[0]]
    min_idx = converged[int(np.argmin([potentials[i] for i in converged]))]
    return solutions[min_idx]


# ----------------------------------------------------------------------------
# Polyakov-loop cubic roots -> complex fugacities (notebook cell 6)
# ----------------------------------------------------------------------------
def roots(a, c):
    if a == c == 1:
        return [1, 1, 1]

    I = 1j
    sqrt3 = cmath.sqrt(3)

    A = (1 + 2 * a**3 - 3 * a * c
         + cmath.sqrt(1 + 4 * a**3 - 6 * a * c - 3 * a * a * c * c + 4 * c**3))

    A13 = A ** (1 / 3)

    two13 = 2 ** (1 / 3)
    two23 = 2 ** (2 / 3)

    num = -9 * a * a + 9 * c

    x1 = a - (two13 * num) / (9 * A13) + A13 / two13
    x2 = a + (1 + I * sqrt3) * num / (9 * two23 * A13) - (1 - I * sqrt3) * A13 / (2 * two13)
    x3 = a + (1 - I * sqrt3) * num / (9 * two23 * A13) - (1 + I * sqrt3) * A13 / (2 * two13)

    return [x1, x2, x3]


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def main():
    global Lamba_CutOff, Gs, m0, Gv, Gd
    import SU2Diquark

    ap = argparse.ArgumentParser(description="Non-local NJL diquark phase shift (ported pipeline)")
    ap.add_argument("--state", default="5", choices=sorted(variable_map), help="parameter set")
    ap.add_argument("--T", type=float, default=180.0)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--T0", type=float, default=270.0)
    ap.add_argument("--aS", type=float, default=5.0)
    ap.add_argument("--aV", type=float, default=5.0)
    ap.add_argument("--aD", type=float, default=5.0)
    ap.add_argument("--gv", type=float, default=0.0001, help="Gv in units of Gs (notebook cell 29)")
    ap.add_argument("--gd", type=float, default=1.0, help="Gd in units of Gs")
    ap.add_argument("--gamma", type=float, default=1e-3)
    ap.add_argument("--zmax", type=float, default=6500.0)
    ap.add_argument("--dz", type=float, default=200.0)
    ap.add_argument("--qmax", type=float, default=1000.0, help="notebook run used 6000")
    ap.add_argument("--pair", default="12", choices=["12", "13", "23", "sum"],
                    help="fugacity pair; 'sum' runs all three like the notebook")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nonlocal_results.csv"))
    args = ap.parse_args()

    Lamba_CutOff, Gs, m0 = variable_map[args.state]
    Gv = args.gv * Gs
    Gd = args.gd * Gs

    print(f"# state={args.state}: Lambda={Lamba_CutOff}  Gs={Gs:.6e}  m0={m0}")
    print(f"# T={args.T}  mu={args.mu}  T0={args.T0}  a=({args.aS},{args.aV},{args.aD})  "
          f"Gv={args.gv}*Gs  Gd={args.gd}*Gs  gamma={args.gamma}")

    t0 = time.perf_counter()
    print("# solving PNJL gap equations...")
    x = np.asarray(Pot_Sol(args.T, args.mu, args.T0), dtype=float)
    l, lbar, sigma, omega = x
    print(f"# gap solution: l={l:.6f}  lbar={lbar:.6f}  sigma={sigma:.6f}  omega={omega:.6f}  "
          f"({time.perf_counter()-t0:.1f}s)")

    y = roots(l, lbar)
    y = [complex(v) for v in y]
    print(f"# fugacities: y1={y[0]:.6f}  y2={y[1]:.6f}  y3={y[2]:.6f}")

    t1 = time.perf_counter()
    if args.pair == "sum":
        v = SU2Diquark.integrate_and_export_Diquark_Sum(
            args.aS, args.aV, args.aD, args.T, args.mu, sigma, omega,
            y[0], y[1], y[2],
            m0, Lamba_CutOff, Gd, args.gamma,
            args.out, -args.zmax, args.zmax, args.dz,
            False, True, True, 1, args.qmax)
    else:
        i, j = int(args.pair[0]) - 1, int(args.pair[1]) - 1
        v = SU2Diquark.integrate_and_export_Diquark_Test(
            args.aS, args.aV, args.aD, args.T, args.mu, sigma, omega,
            y[i], y[j],
            m0, Lamba_CutOff, Gd, args.gamma,
            args.out + f"_{args.pair}", -args.zmax, args.zmax, args.dz,
            False, True, True, 1, args.qmax)
    print(f"# V_{args.pair} = {v}   ({time.perf_counter()-t1:.1f}s)")
    print(f"# CSVs written with prefix: {args.out}" + ("" if args.pair == "sum" else f"_{args.pair}"))


if __name__ == "__main__":
    main()
