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
import torch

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
# variable_map = {
#     "0": (629.5, 2.17 / (629.5)**2, 5.28),
#     "2": (649.2, 2.36 / (649.2)**2, 4.71),
#     "3": (666.5, 2.49 / (666.5)**2, 4.09),
#     "4": (685.8, 2.59 / (685.8)**2, 3.25),
#     "5": (703.442, 2.57512 / (703.442)**2, 2.36668),
#     "6": (891.044, 3.88079 / (891.044)**2, 2.18),
# }


variable_map = {
    "0": (629.540, 2.17576 / (629.540)**2, 5.27697),
    "2": (649.168, 2.35908 / (649.168)**2, 4.70805), #Ln10
    "3": (666.553, 2.49292 / (666.553)**2, 4.09091), #Ln5
    "4": (685.8, 2.59 / (685.8)**2, 3.25), #Ln3
    "5": (703.442, 2.57512 / (703.442)**2, 2.36668), #Ln2
    "6": (891.044, 3.88079 / (891.044)**2, 2.17720), #Exp
}


Nc = 3.0
Nf = 2.0
ND_Integral_Bound = 20000.0   # MeV; thermal distributions decay as exp(-E/T)
DivergentCutOff   = 20000.0   # MeV; G(p) ~ p^{-8} so vacuum integral converges
SOLVER_TOL = 1e-5   # absolute residual; l/lbar normalized by T^4, m/mu_star in MeV

# set in main() from CLI
Lamba_CutOff = Gs = m0 = Gv = Gd = None
aS = aV = aD = None





def G(p):
    return form_factor(aS, p, Lamba_CutOff)


def V(p):
    return form_factor(aV, p, Lamba_CutOff)





def form_factor(a, x, Lambda):
    """Non-local form factor, mode selected by `a` (C++ Form2Factor)."""
    if a == 0:
        return 1#torch.ones_like(x)
    if a == 1:
        return (x <= Lambda).to(x.dtype)
    exponent = {2: 20, 3: 10, 4: 6, 5: 4, 6: None}[int(a)]
    if exponent is None:  # a == 6: Gaussian
        return np.exp(-x * x / (Lambda * Lambda))
    return 1.0 / (1.0 + (x / Lambda) ** exponent)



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
# _PANELS_VAC     = np.array([0., 30., 80., 150., 300., 500., 700., 1000.,
#                              1500., 2500., 5000., 20000.])
def _vac_panels():
    cutoff = DivergentCutOff

    base = np.array([
        0., 30., 80., 150., 300., 500., 700., 1000.,
        1500., 2500., 5000., 20000.
    ])

    panels = base[base < cutoff]
    return np.unique(np.append(panels, cutoff))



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
# def _G_vec(p):
#     return 1.0 / (1.0 + (p / Lamba_CutOff)**4)


# def _V_vec(p):
#     return 1.0 / (1.0 + (p / Lamba_CutOff)**4)

def _G_vec(p):
    return form_factor(aS, p, Lamba_CutOff)


def _V_vec(p):
    return form_factor(aV, p, Lamba_CutOff)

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
# def _pf(T, mu_eff, o):
#     """Fermi momentum hint for dynamic GL panel breakpoint."""
#     msq = max(0.0, mu_eff**2 - M(0, o)**2)
#     return sqrt(msq) if msq > 0 else None

def _pf(T, mu_eff, o):
    """Fermi momentum hint for dynamic GL panel breakpoint."""
    # If mu_eff is crushed by the guess loop, the physical Fermi surface 
    # of the quarks defaults back toward the bare chemical potential scale.
    val = mu_eff**2 - M(0, o)**2
    if val > 0:
        return sqrt(val)
    else:
        # Fallback safeguard: ensures the grid always brackets the high-density scale
        return max(0.0, abs(mu_eff))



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

    C = _gl_panels(vac, _vac_panels()) - _gl_panels(thermal, panels_th)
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

    Q = 3 * _gl_panels(vac_q, _vac_panels()) + T * _gl_panels(logz, panels)
    return T**4 * U + C - 2 * Nf * (4 * pi / (2 * pi)**3) * Q


# ----------------------------------------------------------------------------
# Gap solver (notebook cell 7)
# ----------------------------------------------------------------------------
def Pot_Sol(T, mu, T0=270, a1=5, a2=5, a3=5, warm_start=None):
    global aS, aV, aD, DivergentCutOff

    aS = a1
    aV = a2
    aD = a3

    if aS == 0:
        DivergentCutOff = Lamba_CutOff
    else:
        DivergentCutOff = 20000.0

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
# NJL gap-equation constraints — GL quadrature versions (no Polyakov loop)
# x = [o,w]
# ----------------------------------------------------------------------------


# def _get_dynamic_panels(pf):
#     """Generates an adaptive integration grid centered entirely around the active Fermi step."""
#     if pf is None or pf <= 0:
#         # Fallback for vacuum or zero density
#         return np.array([0., 30., 80., 150., 300., 500., 700., 1000., 1500., 20000.])
    
#     # Dynamically build high-resolution zones bracketing the physical step position
#     panels = [
#         0.0, 
#         0.3 * pf, 
#         0.6 * pf, 
#         0.8 * pf, 
#         pf - 15.0, # Sharp resolution drop-off boundary
#         pf, 
#         pf + 15.0, # Sharp resolution recovery boundary
#         1.2 * pf, 
#         1.5 * pf, 
#         2.0 * pf, 
#         DivergentCutOff
#     ]
#     # Filter out values that exceed our absolute integration ceiling
#     return np.unique([p for p in panels if p <= DivergentCutOff])


# def m_constraint_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])

#     mu_eff = mu - w
#     pf_low = _pf(T, mu_eff, o)
        
#     # Add a secondary breakpoint tracking the high-momentum bare step boundary
#     pf_high = max(0.0, mu) 

#     # Inject both points to fully secure the integration mesh
#     panels_th = _add_breakpoint(_PANELS_THERMAL, pf_low)
#     if pf_high < DivergentCutOff:
#         panels_th = _add_breakpoint(panels_th, pf_high)

#     def vac(p):
#         Gp = _G_vec(p); Mp = m0 + o * Gp
#         return p**2 * (Mp / np.sqrt(p**2 + Mp**2)) * Gp

#     def thermal(p):
#         Gp = _G_vec(p); Vp = _V_vec(p); Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * Vp
#         xp = (Ep_ - mu_p) / T
#         xm = (Ep_ + mu_p) / T

#         fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
#         fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

#         return p**2 * (Mp / Ep_) * Gp * (fp + fm)

#     C = _gl_panels(vac, _vac_panels()) - _gl_panels(thermal, panels_th)

#     return o - 4 * Nf * Nc * Gs / ((2 * pi)**3) * 4 * pi * C




# def mu_star_constraint_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])

#     mu_eff = mu - w
#     pf_low = _pf(T, mu_eff, o)
#     pf_high = max(0.0, mu)

#     # FIX: Use the exact same mesh alignment as the mass constraint
#     panels = _add_breakpoint(_PANELS_THERMAL, pf_low)
#     if pf_high < DivergentCutOff:
#         panels = _add_breakpoint(panels, pf_high)

#     def integrand(p):
#         Vp = _V_vec(p); Gp = _G_vec(p); Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * Vp

#         xp = (Ep_ - mu_p) / T
#         xm = (Ep_ + mu_p) / T

#         fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
#         fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

#         return p**2 * Vp * (fp - fm)

#     C = _gl_panels(integrand, panels)

#     return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


# def Potential_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])

#     C = o**2/(4*Gs) - w**2/(4*Gv)

#     mu_eff = mu - w
#     pf = _pf(T, mu_eff, o)
#     panels = _add_breakpoint(_PANELS_THERMAL, pf)

#     def vac_q(p):
#         Gp = _G_vec(p); Mp = m0 + o * Gp
#         return p**2 * o * Gp * (2*m0 + o*Gp) / (
#             np.sqrt(p**2 + Mp**2) + np.sqrt(p**2 + m0**2)
#         )

#     def thermal(p):
#         Gp = _G_vec(p); Vp = _V_vec(p); Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2)
#         mu_p = mu - w * Vp

#         return p**2 * (
#             np.logaddexp(0, (-(Ep_ - mu_p)/T))
#             +
#             np.logaddexp(0, (-(Ep_ + mu_p)/T))
#         )

#     Q = _gl_panels(vac_q, _vac_panels()) + T * _gl_panels(thermal, panels)

#     return C - 2 * Nf * Nc * (4*pi/(2*pi)**3) * Q



# ============================================================================
# Synchronized Non-Local NJL Gap Equations & Potential (Pure Quad / No p_f)
# ============================================================================

def _get_vac_mesh():
    return np.linspace(0.0, DivergentCutOff, 20)

def _get_thermal_mesh():
    return np.linspace(0.0, ND_Integral_Bound, 20)



def m_constraint_NJL(x, T, mu):
    o, w = float(x[0]), float(x[1])
    vac_mesh = _get_vac_mesh()
    th_mesh = _get_thermal_mesh()

    def vac(p):
        Gp = _G_vec(p)
        Mp = m0 + o * Gp
        return p**2 * (Mp / np.sqrt(p**2 + Mp**2)) * Gp

    def thermal(p):
        Gp = _G_vec(p)
        Vp = _V_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)
        mu_p = mu - w * Vp
        
        xp = (Ep_ - mu_p) / T
        xm = (Ep_ + mu_p) / T

        # Numerically clipped distributions to prevent float/exp overflow warnings
        fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
        fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

        return p**2 * (Mp / Ep_) * Gp * (fp + fm)

    # Both parts utilize the identical global dynamic integration domain
    C = _gl_panels(vac, vac_mesh) - _gl_panels(thermal, th_mesh)

    return o - 4 * Nf * Nc * Gs / ((2 * pi)**3) * 4 * pi * C


def mu_star_constraint_NJL(x, T, mu):
    o, w = float(x[0]), float(x[1])
    mesh = _get_thermal_mesh()

    def integrand(p):
        Vp = _V_vec(p)
        Gp = _G_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)
        mu_p = mu - w * Vp

        xp = (Ep_ - mu_p) / T
        xm = (Ep_ + mu_p) / T

        fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
        fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

        return p**2 * Vp * (fp - fm)

    C = _gl_panels(integrand, mesh)

    return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


def Potential_NJL(x, T, mu):
    o, w = float(x[0]), float(x[1])
    vac_mesh = _get_vac_mesh()
    th_mesh = _get_thermal_mesh()

    C = o**2 / (4 * Gs) - w**2 / (4 * Gv)

    def vac_q(p):
        Gp = _G_vec(p)
        Mp = m0 + o * Gp
        return p**2 * o * Gp * (2 * m0 + o * Gp) / (
            np.sqrt(p**2 + Mp**2) + np.sqrt(p**2 + m0**2)
        )

    def thermal(p):
        Gp = _G_vec(p)
        Vp = _V_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)
        mu_p = mu - w * Vp

        # Use logaddexp to completely protect against high-mu exponential overflows
        term_p = np.logaddexp(0.0, -(Ep_ - mu_p) / T)
        term_m = np.logaddexp(0.0, -(Ep_ + mu_p) / T)

        return p**2 * (term_p + term_m)

    Q = _gl_panels(vac_q, vac_mesh) + T * _gl_panels(thermal, th_mesh)

    return C - 2 * Nf * Nc * (4 * pi / (2 * pi)**3) * Q



def Pot_Sol_NJL(T, mu, a1=5,a2=5,a3=5, warm_start=None):
    global aS, aV, aD, DivergentCutOff

    aS = a1
    aV = a2
    aD = a3

    if aS == 0:
        DivergentCutOff = Lamba_CutOff
    else:
        DivergentCutOff = 20000.0

    def system(x):
        # x = [sigma, omega]
        return [
            m_constraint_NJL(x, T, mu),
            mu_star_constraint_NJL(x, T, mu),
        ]

    if warm_start is not None:
        sol, info, ier, msg = fsolve(
            system,
            np.asarray(warm_start[2:], dtype=float),
            xtol=1e-12,
            maxfev=50000,
            full_output=True
        )

        sigma, omega = sol

        sol_full = np.array([1.0, 1.0, sigma, omega])

        if ier == 1 and np.linalg.norm(system(sol)) < SOLVER_TOL:
            return sol_full

    guesses = [
        [100, mu],
        [10, mu],
        [300, 0],
        [50, 0],
        [200, 0],
    ]

    solutions = []
    residuals = []
    potentials = []

    for guess in guesses:
        sol, info, ier, msg = fsolve(
            system,
            guess,
            xtol=1e-12,
            maxfev=50000,
            full_output=True
        )

        sigma, omega = sol

        sol_full = np.array([1.0, 1.0, sigma, omega])

        res = np.linalg.norm(system(sol))
        omega_pot = Potential_NJL(sol, T, mu)

        solutions.append(sol_full)
        residuals.append(res)
        potentials.append(omega_pot)

    converged = [
        i for i, r in enumerate(residuals)
        if r < SOLVER_TOL
    ]

    if len(converged) == 0:
        best_idx = int(np.argmin(residuals))
        raise RuntimeError(
            f"NJL gap solve did not converge at T={T:g}, mu={mu:g}; "
            f"best residual={residuals[best_idx]:.3e}, "
            f"solution={solutions[best_idx]}"
        )

    if len(converged) == 1:
        return solutions[converged[0]]

    min_idx = converged[
        int(np.argmin([potentials[i] for i in converged]))
    ]

    return solutions[min_idx]



import matplotlib.pyplot as plt


# # ----------------------------------------------------------------------------
# # Driver
# # ----------------------------------------------------------------------------
# def main():

#     global Lamba_CutOff, Gs, m0, Gv, Gd
#     global aS, aV, aD

#     Lamba_CutOff, Gs, m0 = variable_map["5"]

#     aS = aV = 5

#     Gv = 1.0 * Gs
#     Gd = 1.0 * Gs

#     mu = 0.0

#     Ts = np.linspace(10, 400, 80)

#     pressure = []
#     sigma = []
#     omega = []

#     warm = None

#     for T in Ts:

#         print("T =", T)

#         # NJL gap solution
#         x = Pot_Sol_NJL(
#             T,
#             mu,
#             warm_start=warm
#         )

#         warm = x

#         # x returned as [1, 1, sigma, omega]
#         sigma_i = x[2]
#         omega_i = x[3]

#         sigma.append(sigma_i)
#         omega.append(omega_i)

#         # Pressure = - thermodynamic potential
#         P = -Potential_NJL(
#             x[2:],
#             T,
#             mu
#         )

#         pressure.append(P)

#     # Convert to numpy arrays
#     Ts = np.asarray(Ts)
#     pressure = np.asarray(pressure)
#     sigma = np.asarray(sigma)
#     omega = np.asarray(omega)

#     # Save numerical data only
#     data = np.column_stack([
#         Ts,
#         pressure,
#         pressure / Ts**4 - pressure[0] / Ts**4,
#         sigma,
#         omega
#     ])

#     np.savetxt(
#         "NJL_data.csv",
#         data,
#         delimiter=",",
#         header="T,Pressure,Pressure_over_T4_subtracted,Sigma,Omega",
#         comments=""
#     )

#     print("Data saved to NJL_data.csv")

#     # -------------------------
#     # Plot pressure
#     # -------------------------
#     plt.figure()

#     plt.plot(
#         Ts,
#         pressure / Ts**4 - pressure[0] / Ts**4,
#         label="P_NJL"
#     )

#     plt.xlabel("T [MeV]")
#     plt.ylabel("Pressure")
#     plt.legend()
#     plt.grid()

#     # -------------------------
#     # Plot mean fields
#     # -------------------------
#     plt.figure()

#     plt.plot(Ts, sigma, label="sigma")
#     plt.plot(Ts, omega, label="omega")

#     plt.xlabel("T [MeV]")
#     plt.ylabel("Mean field")
#     plt.legend()
#     plt.grid()

#     # Show plots in windows, but do NOT save them
#     plt.show()


# if __name__ == "__main__":
#     main()
def main():
    global Lamba_CutOff, Gs, m0, Gv, Gd
    global aS, aV, aD

    import argparse
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # ---------------------------------------------------------
    # Arguments
    # ---------------------------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["NJL", "PNJL"], default="PNJL")
    parser.add_argument("--state", choices=list(variable_map.keys()), default="5")
    parser.add_argument("--T0", type=float, default=270.0)
    parser.add_argument("--Tmin", type=float, default=10.0)
    parser.add_argument("--Tmax", type=float, default=500.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--weight_sigma", type=float, default=0.15)
    args = parser.parse_args()

    if args.weight_sigma <= 0:
        raise ValueError("weight_sigma must be positive.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    dtype = torch.float64

    # Fixed eighth-order expansion in mu
    degree = 4

    # ---------------------------------------------------------
    # Model parameters
    # ---------------------------------------------------------
    model = args.model.upper()
    Lamba_CutOff, Gs, m0 = variable_map[args.state]

    aS = aV = aD = int(args.state)
    Gv = 1 * Gs
    Gd = Gs

    print("=" * 55)
    print(f"Model        : {model}")
    print(f"State        : {args.state}")
    print(f"Device       : {device}")
    print(f"Lambda       : {Lamba_CutOff:.3f} MeV")
    print(f"Gs           : {Gs:.8e} MeV^-2")
    print(f"m0           : {m0:.3f} MeV")
    print(f"Weight sigma : {args.weight_sigma}")
    print("Fit          : Fixed 8th order")
    print("=" * 55)

    # ---------------------------------------------------------
    # Solver and pressure
    # ---------------------------------------------------------
    if model == "PNJL":

        def solve_gap(T, mu, warm_start=None):
            return Pot_Sol(
                T, mu, T0=args.T0,
                a1=aS, a2=aV, a3=aD,
                warm_start=warm_start
            )

        def calculate_pressure(x, T, mu):
            return -Potential_PNJL(x, T, mu, T0=args.T0)

    else:

        def solve_gap(T, mu, warm_start=None):
            return Pot_Sol_NJL(
                T, mu,
                a1=aS, a2=aV, a3=aD,
                warm_start=warm_start
            )

        def calculate_pressure(x, T, mu):
            return -Potential_NJL(x[2:], T, mu)

    # ---------------------------------------------------------
    # Temperature grid: three regions
    # Adjust the number of points independently
    # ---------------------------------------------------------
    T1 = np.linspace(args.Tmin, 180, 20)
    T2 = np.linspace(180, 250, 100)
    T3 = np.linspace(250, args.Tmax, 40)

    Ts = np.unique(np.concatenate([T1, T2, T3]))

    print(f"\nTotal temperature points: {len(Ts)}")

    # ---------------------------------------------------------
    # Chemical-potential grid
    # ---------------------------------------------------------
    mu_over_T = np.array([
        0.00, 0.03, 0.06, 0.10, 0.14,
        0.18, 0.22, 0.26, 0.30, 0.50
    ])

    # ---------------------------------------------------------
    # Gaussian weighted polynomial fitting
    # ---------------------------------------------------------
    def weighted_polyfit(x, y):

        # x = (mu/T)^2
        u = torch.sqrt(torch.clamp(x, min=0.0))

        # Gaussian weights
        weights = torch.exp(
            -0.5 * (u / args.weight_sigma)**2
        )

        # Fixed polynomial degree 4 in x
        powers = torch.arange(
            degree + 1, dtype=dtype, device=device
        )

        A = x[:, None] ** powers[None, :]

        # Weighted least squares
        sqrt_w = torch.sqrt(weights)

        Aw = A * sqrt_w[:, None]
        yw = y * sqrt_w

        return torch.linalg.lstsq(
            Aw, yw[:, None]
        ).solution[:, 0]

    # ---------------------------------------------------------
    # Reference pressure
    # ---------------------------------------------------------
    print("\nCalculating reference pressure...")

    x_ref = solve_gap(1.0, 0.0)
    P_ref = calculate_pressure(x_ref, 1.0, 0.0)

    print(f"Reference pressure = {P_ref:.8e}")

    # ---------------------------------------------------------
    # Storage
    # ---------------------------------------------------------
    results = {
        "P_T4": [],
        "chi2": [],
        "chi4": []
    }

    warm_mu0 = None

    # ---------------------------------------------------------
    # Temperature scan
    # ---------------------------------------------------------
    for iT, T in enumerate(Ts):

        print(f"\n[{iT+1}/{len(Ts)}] T={T:.2f} MeV")

        Ps = []
        warm = warm_mu0

        # Solve gap equations
        for mu in T * mu_over_T:

            try:
                x = solve_gap(T, mu, warm_start=warm)
                warm = np.asarray(x).copy()

                if np.isclose(mu, 0.0):
                    warm_mu0 = np.asarray(x).copy()

                pressure = calculate_pressure(x, T, mu)
                Ps.append(float(pressure))

                print(
                    f"  mu/T={mu/T:.2f}, "
                    f"mu={mu:.3f}, "
                    f"P={pressure:.8e}"
                )

            except RuntimeError as e:
                print(f"WARNING: T={T:.2f}, mu={mu:.3f}: {e}")
                Ps.append(np.nan)

        Ps = np.asarray(Ps)

        # Check mu=0 pressure
        if not np.isfinite(Ps[0]):
            for q in results:
                results[q].append(np.nan)
            continue

        P_norm = (Ps[0] - P_ref) / T**4

        # Dimensionless fitting variables
        x_all = torch.as_tensor(
            mu_over_T**2, dtype=dtype, device=device
        )

        y_all = torch.as_tensor(
            Ps / T**4, dtype=dtype, device=device
        )

        valid = torch.isfinite(y_all)

        x_fit = x_all[valid]
        y_fit = y_all[valid]

        # -----------------------------------------------------
        # Single weighted eighth-order fit
        # -----------------------------------------------------
        if x_fit.numel() < degree + 1:

            chi2 = chi4 = np.nan

        else:

            coeffs = weighted_polyfit(x_fit, y_fit)

            chi2 = 2.0 * coeffs[1].item()
            chi4 = 24.0 * coeffs[2].item()

        results["P_T4"].append(P_norm)
        results["chi2"].append(chi2)
        results["chi4"].append(chi4)

        print(
            f"  Weighted fit: "
            f"chi2={chi2:.8e}, "
            f"chi4={chi4:.8e}"
        )

    # ---------------------------------------------------------
    # Save CSV
    # ---------------------------------------------------------
    data = np.column_stack([
        Ts,
        results["P_T4"],
        results["chi2"],
        results["chi4"]
    ])

    filename = f"{model}-Quark-Nl{args.state}-Gv0.0.csv"

    np.savetxt(
        filename,
        data,
        delimiter=",",
        fmt="%.10e",
        header="T,P_T4,chi2,chi4",
        comments=""
    )

    print(f"\nResults saved: {filename}")

    # ---------------------------------------------------------
    # Plot susceptibilities
    # ---------------------------------------------------------
    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 8),
        sharex=True
    )

    axes[0].plot(
        Ts, results["chi2"],
        color="steelblue",
        label=r"$\chi_2$"
    )

    axes[1].plot(
        Ts, results["chi4"],
        color="darkorange",
        label=r"$\chi_4$"
    )

    axes[0].set_ylabel(r"$\chi_2$")
    axes[1].set_ylabel(r"$\chi_4$")
    axes[1].set_xlabel("T [MeV]")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"{model} | State={args.state} | "
        rf"8th-order weighted fit ($\sigma={args.weight_sigma}$)"
    )

    plt.tight_layout()

    plotfile = f"{model}_state{args.state}_weighted_fit.png"

    plt.savefig(
        plotfile,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Plot saved: {plotfile}")

    plt.show()


if __name__ == "__main__":
    main()




# def main():
#     global Lamba_CutOff, Gs, m0, Gv, Gd
#     global aS, aV, aD
#     import SU2Diquark

#     ap = argparse.ArgumentParser(description="Non-local NJL diquark phase shift (ported pipeline)")
#     ap.add_argument("--state", default="5", choices=sorted(variable_map), help="parameter set")
#     ap.add_argument("--T", type=float, default=180.0)
#     ap.add_argument("--mu", type=float, default=0.0)
#     ap.add_argument("--T0", type=float, default=270.0)
#     ap.add_argument("--aS", type=float, default=5.0)
#     ap.add_argument("--aV", type=float, default=5.0)
#     ap.add_argument("--aD", type=float, default=5.0)
#     ap.add_argument("--gv", type=float, default=0.0001, help="Gv in units of Gs (notebook cell 29)")
#     ap.add_argument("--gd", type=float, default=1.0, help="Gd in units of Gs")
#     ap.add_argument("--gamma", type=float, default=1e-3)
#     ap.add_argument("--zmax", type=float, default=6500.0)
#     ap.add_argument("--dz", type=float, default=200.0)
#     ap.add_argument("--qmax", type=float, default=1000.0, help="notebook run used 6000")
#     ap.add_argument("--pair", default="12", choices=["12", "13", "23", "sum"],
#                     help="fugacity pair; 'sum' runs all three like the notebook")
#     ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nonlocal_results.csv"))
#     args = ap.parse_args()

#     Lamba_CutOff, Gs, m0 = variable_map[args.state]

    
#     aS = args.aS
#     aV = args.aV
#     aD = args.aD

#     Gv = args.gv * Gs
#     Gd = args.gd * Gs

#     print(f"# state={args.state}: Lambda={Lamba_CutOff}  Gs={Gs:.6e}  m0={m0}")
#     print(f"# T={args.T}  mu={args.mu}  T0={args.T0}  a=({args.aS},{args.aV},{args.aD})  "
#           f"Gv={args.gv}*Gs  Gd={args.gd}*Gs  gamma={args.gamma}")

#     t0 = time.perf_counter()
#     print("# solving PNJL gap equations...")
#     x = np.asarray(Pot_Sol(args.T, args.mu, args.T0), dtype=float)
#     l, lbar, sigma, omega = x
#     print(f"# gap solution: l={l:.6f}  lbar={lbar:.6f}  sigma={sigma:.6f}  omega={omega:.6f}  "
#           f"({time.perf_counter()-t0:.1f}s)")

#     y = roots(l, lbar)
#     y = [complex(v) for v in y]
#     print(f"# fugacities: y1={y[0]:.6f}  y2={y[1]:.6f}  y3={y[2]:.6f}")

#     t1 = time.perf_counter()
#     if args.pair == "sum":
#         v = SU2Diquark.integrate_and_export_Diquark_Sum(
#             args.aS, args.aV, args.aD, args.T, args.mu, sigma, omega,
#             y[0], y[1], y[2],
#             m0, Lamba_CutOff, Gd, args.gamma,
#             args.out, -args.zmax, args.zmax, args.dz,
#             False, True, True, 1, args.qmax)
#     else:
#         i, j = int(args.pair[0]) - 1, int(args.pair[1]) - 1
#         v = SU2Diquark.integrate_and_export_Diquark_Test(
#             args.aS, args.aV, args.aD, args.T, args.mu, sigma, omega,
#             y[i], y[j],
#             m0, Lamba_CutOff, Gd, args.gamma,
#             args.out + f"_{args.pair}", -args.zmax, args.zmax, args.dz,
#             False, True, True, 1, args.qmax)
#     print(f"# V_{args.pair} = {v}   ({time.perf_counter()-t1:.1f}s)")
#     print(f"# CSVs written with prefix: {args.out}" + ("" if args.pair == "sum" else f"_{args.pair}"))


# if __name__ == "__main__":
#     main()
