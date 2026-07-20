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
ND_Integral_Bound = 20000.0   # MeV; thermal distributions decay as exp(-E/T)
DivergentCutOff   = 20000.0   # MeV; G(p) ~ p^{-8} so vacuum integral converges
SOLVER_TOL = 1e-6   # absolute residual; l/lbar normalized by T^4, m/mu_star in MeV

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


# ----------------------------------------------------------------------------
# Gauss-Legendre quadrature infrastructure (replaces adaptive scipy.quad)
# Each constraint function builds the integrand as a numpy vectorized call,
# then evaluates it on fixed GL panels — ~50x faster than scipy.quad.
# ----------------------------------------------------------------------------
_GL_N = 96
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)

# Fixed panel edges covering the momentum range [0, ND_Integral_Bound]
_PANELS_THERMAL = np.array([0., 30., 80., 150., 300., 500., 700., 1000.,
                             1500., 2500., 5000., 20000.])
_PANELS_VAC     = np.array([0., 30., 80., 150., 300., 500., 700., 1000.,
                             1500., 2500., 5000., 20000.])


def _gl_panels(func_vec, panels):
    """Gauss-Legendre quadrature on each [a,b] sub-interval; sum over panels.

    func_vec must accept a 1-D numpy array and return an array of the same size.
    """
    total = 0.0
    for a, b in zip(panels[:-1], panels[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        pts = mid + half * _gl_x          # shape (N,)
        total += half * np.dot(_gl_w, func_vec(pts))
    return total


def _add_breakpoint(panels, pf):
    """Insert pf-ε, pf, pf+ε as panel boundaries to capture Fermi step."""
    if pf is None or pf <= 0 or pf >= panels[-1]:
        return panels
    extra = np.array([max(0.0, pf - 15.0), pf, pf + 15.0])
    return np.unique(np.concatenate([panels, extra]))


# Vectorized form-factor helpers (work on numpy arrays)
def _G_vec(p):
    return 1.0 / (1.0 + (p / Lamba_CutOff)**4)


def _V_vec(p):
    return 1.0 / (1.0 + (p / Lamba_CutOff)**4)


def _M_vec(p, o):
    return m0 + o * _G_vec(p)


def _Ep_vec(p, o):
    return np.sqrt(p**2 + _M_vec(p, o)**2)


def _Mu_vec(p, mu, w):
    return mu - w * _V_vec(p)


def _fp_vec(x, l, lbar):
    """Vectorized fp: x = (Ep - mu_eff)/T array. Returns array in [0,1]."""
    mask = x >= 0.0
    y  = np.exp(-np.where(mask,  x, 0.0))   # y  = exp(-x)  where x>=0
    yi = np.exp( np.where(~mask, x, 0.0))   # yi = exp(x)   where x<0
    y  = np.where(mask,  y,  0.0)
    yi = np.where(~mask, yi, 0.0)
    z_ab = 1.0 + 3.0*l*y  + 3.0*lbar*y**2  + y**3
    z_be = yi**3 + 3.0*l*yi**2 + 3.0*lbar*yi + 1.0
    f_ab = (l*y  + 2.0*lbar*y**2  + y**3 ) / np.where(z_ab > 0, z_ab, 1.0)
    f_be = (l*yi**2 + 2.0*lbar*yi + 1.0  ) / np.where(z_be > 0, z_be, 1.0)
    return np.where(mask, f_ab, f_be)


def _fm_vec(x_neg, l, lbar):
    """fm at -mu_eff: x_neg = (Ep + mu_eff)/T (always > 0 for physical mu)."""
    return _fp_vec(x_neg, lbar, l)


def _exp_over_zp_vec(x, l, lbar):
    """3*exp(-x)/zp(x) vectorized. x = (Ep - mu_eff)/T."""
    mask = x >= 0.0
    y  = np.exp(-np.where(mask,  x, 0.0))
    yi = np.exp( np.where(~mask, x, 0.0))
    y  = np.where(mask,  y,  0.0)
    yi = np.where(~mask, yi, 0.0)
    z_ab = 1.0 + 3.0*l*y  + 3.0*lbar*y**2  + y**3
    z_be = yi**3 + 3.0*l*yi**2 + 3.0*lbar*yi + 1.0
    r_ab = 3.0 * y  / np.where(z_ab > 0, z_ab, 1.0)
    r_be = 3.0 * yi**2 / np.where(z_be > 0, z_be, 1.0)
    return np.where(mask, r_ab, r_be)


def _exp2_over_zm_vec(x, l, lbar):
    """3*exp(-2x)/zm(x) vectorized. x = (Ep + mu_eff)/T (any sign)."""
    mask = x >= 0.0
    y  = np.exp(-np.where(mask,  x, 0.0))
    yi = np.exp( np.where(~mask, x, 0.0))
    y  = np.where(mask,  y,  0.0)
    yi = np.where(~mask, yi, 0.0)
    z_ab = 1.0 + 3.0*lbar*y  + 3.0*l*y**2  + y**3
    z_be = yi**3 + 3.0*lbar*yi**2 + 3.0*l*yi + 1.0
    r_ab = 3.0 * y**2 / np.where(z_ab > 0, z_ab, 1.0)
    r_be = 3.0 * yi   / np.where(z_be > 0, z_be, 1.0)
    return np.where(mask, r_ab, r_be)


def _log_zp_vec(x, l, lbar):
    """log(zp) vectorized. x = (Ep - mu_eff)/T."""
    mask = x >= 0.0
    y  = np.exp(-np.where(mask,  x, 0.0))
    yi = np.exp( np.where(~mask, x, 0.0))
    y  = np.where(mask,  y,  0.0)
    yi = np.where(~mask, yi, 0.0)
    z_ab = 1.0 + 3.0*l*y  + 3.0*lbar*y**2  + y**3
    z_be = yi**3 + 3.0*l*yi**2 + 3.0*lbar*yi + 1.0
    return np.where(mask, np.log(np.where(z_ab > 0, z_ab, 1.0)),
                    -3.0*x + np.log(np.where(z_be > 0, z_be, 1.0)))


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


def _stable_fp_zp(x, l, lbar):
    """Stable Polyakov occupation number and partition sum.

    x = (Ep - mu_eff) / T  (can be negative when p < Fermi surface).

    Returns (fp, zp) without intermediate overflow.
    Case x >= 0: y = exp(-x) in [0,1]; direct formula.
    Case x <  0: divide num/denom by y^3; use yi = exp(x) = 1/y in [0,1].
    """
    if x >= 0.0:
        y = exp(-x)
        z = 1.0 + 3.0 * l * y + 3.0 * lbar * y**2 + y**3
        f = (l * y + 2.0 * lbar * y**2 + y**3) / z
    else:
        yi = exp(x)                            # 1/y, in (0,1]
        # zp / y^3 = yi^3 + 3*l*yi^2 + 3*lbar*yi + 1
        z_norm = yi**3 + 3.0 * l * yi**2 + 3.0 * lbar * yi + 1.0
        # fp numerator / y^3 = l*yi^2 + 2*lbar*yi + 1
        f = (l * yi**2 + 2.0 * lbar * yi + 1.0) / z_norm
        z = z_norm / yi**3                     # = zp (for callers that need it)
    return f, z


def zp(p, T, mu, o, l, lbar):
    x = (Ep(p, o) - mu) / T
    _, z = _stable_fp_zp(x, l, lbar)
    return z


def zm(p, T, mu, o, l, lbar):
    return zp(p, T, -mu, o, lbar, l)


def fp(p, T, mu, o, l, lbar):
    x = (Ep(p, o) - mu) / T
    f, _ = _stable_fp_zp(x, l, lbar)
    return f


def fm(p, T, mu, o, l, lbar):
    return fp(p, T, -mu, o, lbar, l)


def _log_zp_stable(x, l, lbar):
    """Numerically stable log(zp) where x = (Ep - mu_eff)/T."""
    if x >= 0.0:
        y = exp(-x)
        return log(1.0 + 3.0*l*y + 3.0*lbar*y**2 + y**3)
    else:
        yi = exp(x)                            # 1/y, in (0,1]
        # log(zp) = -3*x + log(yi^3 + 3l*yi^2 + 3lbar*yi + 1)
        return -3.0*x + log(yi**3 + 3.0*l*yi**2 + 3.0*lbar*yi + 1.0)


def log_zp(p, T, mu, o, l, lbar):
    return _log_zp_stable((Ep(p, o) - mu) / T, l, lbar)


def log_zm(p, T, mu, o, l, lbar):
    return _log_zp_stable((Ep(p, o) + mu) / T, lbar, l)


def a1(T, T0):
    return 3.51 - 2.47 * (T0 / T) + 15.22 * (T0 / T)**2


def b1(T, T0):
    return -1.75 * (T0 / T)**3


# ----------------------------------------------------------------------------
# PNJL gap-equation constraints — GL quadrature versions (fast)
# ----------------------------------------------------------------------------
def _pf(T, mu_eff, o):
    """Fermi momentum hint for dynamic GL panel breakpoint."""
    msq = max(0.0, mu_eff**2 - M(0, o)**2)
    return sqrt(msq) if msq > 0 else None


def m_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    mu_eff = mu - w * (Lamba_CutOff**2 / (Lamba_CutOff**2))**2   # w~0 approx
    pf = _pf(T, mu_eff, o)
    panels_th = _add_breakpoint(_PANELS_THERMAL, pf)

    def vac(p):
        Gp = _G_vec(p); Mp = m0 + o * Gp
        return p**2 * (Mp / np.sqrt(p**2 + Mp**2)) * Gp

    def thermal(p):
        Gp = _G_vec(p); Vp = _V_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * Vp
        xp = (Ep_ - mu_p) / T; xm = (Ep_ + mu_p) / T
        return p**2 * (Mp / Ep_) * Gp * (_fp_vec(xp, l, lbar) + _fm_vec(xm, l, lbar))

    C = _gl_panels(vac, _PANELS_VAC) - _gl_panels(thermal, panels_th)
    return o - 4 * Nf * Nc * Gs / ((2 * pi)**3) * 4 * pi * C


def mu_star_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    mu_eff = mu - w
    pf = _pf(T, mu_eff, o)
    panels = _add_breakpoint(_PANELS_THERMAL, pf)

    def integrand(p):
        Vp = _V_vec(p); Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * Vp
        xp = (Ep_ - mu_p) / T; xm = (Ep_ + mu_p) / T
        return p**2 * Vp * (_fp_vec(xp, l, lbar) - _fm_vec(xm, l, lbar))

    C = _gl_panels(integrand, panels)
    return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


def l_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    pf = _pf(T, mu - w, o)
    panels = _add_breakpoint(_PANELS_THERMAL, pf)

    def int1(p):   # 3*exp(-(Ep-mu_p)/T) / zp
        Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * _V_vec(p)
        return p**2 * _exp_over_zp_vec((Ep_ - mu_p) / T, l, lbar)

    def int2(p):   # 3*exp(-2*(Ep+mu_p)/T) / zm
        Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * _V_vec(p)
        return p**2 * _exp2_over_zm_vec((Ep_ + mu_p) / T, l, lbar)

    C = _gl_panels(int1, panels) + _gl_panels(int2, _PANELS_THERMAL)
    denom = 1 - 6*lbar*l + 4*(lbar**3 + l**3) - 3*(lbar*l)**2
    return ((-(1/2)*a1(T, T0)*lbar
             + b1(T, T0)*(-6*lbar + 12*l**2 - 6*l*lbar**2) / denom)
            - 2 * Nf / (T**3 * (2 * pi)**3) * 4 * pi * C)


def lbar_constraint_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    pf = _pf(T, -(mu - w), o)
    panels = _add_breakpoint(_PANELS_THERMAL, pf)

    def int1(p):   # 3*exp(-(Ep+mu_p)/T) / zm
        Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * _V_vec(p)
        return p**2 * _exp_over_zp_vec((Ep_ + mu_p) / T, lbar, l)

    def int2(p):   # 3*exp(-2*(Ep-mu_p)/T) / zp
        Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * _V_vec(p)
        return p**2 * _exp2_over_zm_vec((Ep_ - mu_p) / T, lbar, l)

    C = _gl_panels(int1, _PANELS_THERMAL) + _gl_panels(int2, panels)
    denom = 1 - 6*lbar*l + 4*(lbar**3 + l**3) - 3*(lbar*l)**2
    return ((-(1/2)*a1(T, T0)*l
             + b1(T, T0)*(-6*l + 12*lbar**2 - 6*lbar*l**2) / denom)
            - 2 * Nf / (T**3 * (2 * pi)**3) * 4 * pi * C)


def Potential_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    U = -(1/2)*a1(T, T0)*lbar*l + b1(T, T0)*log(
        1 - 6*lbar*l + 4*(lbar**3+l**3) - 3*(lbar*l)**2)
    C = o**2/(4*Gs) - w**2/(4*Gv)
    mu_eff = mu - w
    pf = _pf(T, mu_eff, o)
    panels = _add_breakpoint(_PANELS_THERMAL, pf)

    def vac_q(p):
        Gp = _G_vec(p); Mp = m0 + o * Gp
        return p**2 * o * Gp * (2*m0 + o*Gp) / (np.sqrt(p**2+Mp**2) + np.sqrt(p**2+m0**2))

    def logz(p):
        Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * _V_vec(p)
        return p**2 * (_log_zp_vec((Ep_ - mu_p)/T, l, lbar)
                       + _log_zp_vec((Ep_ + mu_p)/T, lbar, l))

    Q = 3 * _gl_panels(vac_q, _PANELS_VAC) + T * _gl_panels(logz, panels)
    return T**4 * U + C - 2 * Nf * (4 * pi / (2 * pi)**3) * Q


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
                                     xtol=1e-12, maxfev=50000, full_output=True)
        sol[0] = np.clip(sol[0], 0, 1)
        sol[1] = np.clip(sol[1], 0, 1)
        sol[2] = np.clip(sol[2], -m0, 350)
        sol[3] = np.clip(sol[3], 0, mu + 0.1)
        if ier == 1 and np.linalg.norm(system(sol)) < SOLVER_TOL:
            return sol

    guesses = [
        np.asarray(warm_start, dtype=float) if warm_start is not None else
        [0.5, 0.5, 100, mu],
        [0.99, 0.99, 10, mu],   # low sigma -> restored
        [0, 0, 300, 0],         # high sigma -> broken
        [0.4, 0.4, 50, 0],
        [0.3, 0.3, 200, 0],
    ]

    solutions, residuals, potentials = [], [], []

    for i, guess in enumerate(guesses):
        sol, info, ier, msg = fsolve(system, guess, xtol=1e-12, maxfev=50000, full_output=True)
        sol[0] = np.clip(sol[0], 0, 1)
        sol[1] = np.clip(sol[1], 0, 1)
        sol[2] = np.clip(sol[2], -m0, 350)
        sol[3] = np.clip(sol[3], 0, mu + 0.1)

        res = np.linalg.norm(system(sol))
        omega = Potential_PNJL(sol, T, mu, T0)

        solutions.append(sol)
        residuals.append(res)
        potentials.append(omega)

    converged = [i for i, r in enumerate(residuals) if r < SOLVER_TOL]

    if len(converged) == 0:
        best_idx = int(np.argmin(residuals))
        raise RuntimeError(
            f"PNJL gap solve did not converge at T={T:g}, mu={mu:g}; "
            f"best residual={residuals[best_idx]:.3e}, "
            f"solution={solutions[best_idx]}"
        )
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
