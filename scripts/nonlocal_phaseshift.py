#!/usr/bin/env python
"""Non-local 2-colour NJL/PNJL mean-field gap equations (library + CLI).

Library use (imported by ColdRun.py, chi_fit_study.py, plot_phaseshift_q0.py,
mean_field_debug.py, ...): parameter sets ``variable_map`` (state -> Lambda,
Gs, m0), non-local form factors, the PNJL gap solver ``Pot_Sol`` /
thermodynamic potential ``Potential_PNJL``, the NJL solver ``Pot_Sol_NJL`` /
``Potential_NJL``, and the Polyakov-loop cubic roots ``roots(l, lbar)``.
NOTE: the solver functions read the module globals Lamba_CutOff, Gs, m0, Gv
(set by main(), or by the importing script) -- set them before calling.

Historically this file also drove the SU2Diquark (SWIG) phase-shift export
(ported from SU2-NJL/ipy/Non-Local.ipynb); that part is no longer called here.

CLI (main): scans the mean fields (l, lbar, sigma, omega) along T at mu=0, or
along mu at fixed T, and shows a matplotlib figure (nothing is written to
disk).  Run ``python nonlocal_phaseshift.py --help`` for the options.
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
_GL_N = 1000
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



# def m_constraint_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])
#     vac_mesh = _get_vac_mesh()
#     th_mesh = _get_thermal_mesh()

#     def vac(p):
#         Gp = _G_vec(p)
#         Mp = m0 + o * Gp
#         return p**2 * (Mp / np.sqrt(p**2 + Mp**2)) * Gp

#     def thermal(p):
#         Gp = _G_vec(p)
#         Vp = _V_vec(p)
#         Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2)
#         mu_p = mu - w * Vp
        
#         xp = (Ep_ - mu_p) / T
#         xm = (Ep_ + mu_p) / T

#         # Numerically clipped distributions to prevent float/exp overflow warnings
#         fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
#         fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

#         return p**2 * (Mp / Ep_) * Gp * (fp + fm)

#     # Both parts utilize the identical global dynamic integration domain
#     C = _gl_panels(vac, vac_mesh) - _gl_panels(thermal, th_mesh)

#     return o - 4 * Nf * Nc * Gs / ((2 * pi)**3) * 4 * pi * C


# def mu_star_constraint_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])
#     mesh = _get_thermal_mesh()

#     def integrand(p):
#         Vp = _V_vec(p)
#         Gp = _G_vec(p)
#         Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2)
#         mu_p = mu - w * Vp

#         xp = (Ep_ - mu_p) / T
#         xm = (Ep_ + mu_p) / T

#         fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
#         fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

#         return p**2 * Vp * (fp - fm)

#     C = _gl_panels(integrand, mesh)

#     return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


# def Potential_NJL(x, T, mu):
#     o, w = float(x[0]), float(x[1])
#     vac_mesh = _get_vac_mesh()
#     th_mesh = _get_thermal_mesh()

#     C = o**2 / (4 * Gs) - w**2 / (4 * Gv)

#     def vac_q(p):
#         Gp = _G_vec(p)
#         Mp = m0 + o * Gp
#         return p**2 * o * Gp * (2 * m0 + o * Gp) / (
#             np.sqrt(p**2 + Mp**2) + np.sqrt(p**2 + m0**2)
#         )

#     def thermal(p):
#         Gp = _G_vec(p)
#         Vp = _V_vec(p)
#         Mp = m0 + o * Gp
#         Ep_ = np.sqrt(p**2 + Mp**2)
#         mu_p = mu - w * Vp

#         # Use logaddexp to completely protect against high-mu exponential overflows
#         term_p = np.logaddexp(0.0, -(Ep_ - mu_p) / T)
#         term_m = np.logaddexp(0.0, -(Ep_ + mu_p) / T)

#         return p**2 * (term_p + term_m)

#     Q = _gl_panels(vac_q, vac_mesh) + T * _gl_panels(thermal, th_mesh)

#     return C - 2 * Nf * Nc * (4 * pi / (2 * pi)**3) * Q


def fermi_distributions(Ep, mu_p, T):
    if T < 1.0:
        fp = np.where(Ep < mu_p, 1.0, 0.0)
        fm = np.where(Ep < -mu_p, 1.0, 0.0)
    else:
        xp = (Ep - mu_p) / T
        xm = (Ep + mu_p) / T

        fp = 1.0 / (np.exp(np.clip(xp, -700, 700)) + 1.0)
        fm = 1.0 / (np.exp(np.clip(xm, -700, 700)) + 1.0)

    return fp, fm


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

        fp, fm = fermi_distributions(Ep_, mu_p, T)

        return p**2 * (Mp / Ep_) * Gp * (fp + fm)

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

        fp, fm = fermi_distributions(Ep_, mu_p, T)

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

        if T < 1.0:
            term_p = np.maximum(mu_p - Ep_, 0.0)
            term_m = np.maximum(-mu_p - Ep_, 0.0)
            return p**2 * (term_p + term_m)

        term_p = np.logaddexp(0.0, -(Ep_ - mu_p) / T)
        term_m = np.logaddexp(0.0, -(Ep_ + mu_p) / T)

        return p**2 * (term_p + term_m)

    Q = _gl_panels(vac_q, vac_mesh) + _gl_panels(thermal, th_mesh)

    if T >= 1.0:
        Q = _gl_panels(vac_q, vac_mesh) + T * _gl_panels(thermal, th_mesh)
    else:
        Q = _gl_panels(vac_q, vac_mesh) + _gl_panels(thermal, th_mesh)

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












def solve_point(T, mu, aS=5,aV=5,aD=5 , gv=1e-4, gd=1.0,
                T0=270.0, warm_start=None, polyakov=True):
    """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""

    # aS determines the parameter-state
    state = str(int(round(float(aS))))

    if state not in variable_map:
        raise ValueError(
            f"Invalid aS={aS}. Available states: "
            f"{sorted(variable_map.keys())}"
        )

    Lamba_CutOff, Gs, m0 = variable_map[state]
    Gv = gv * Gs
    Gd = gd * Gs


    if polyakov:
        # PNJL
        x = np.asarray(
            Pot_Sol(T, mu, T0, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    else:
        # NJL: append fixed Polyakov values
        # Pot_Sol_NJL returns [sigma, omega]
        x = np.asarray(
            Pot_Sol_NJL(T, mu,a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    if len(x) == 2:
        sigma, omega = x
        x = np.array([1.0, 1.0, sigma, omega])


    l, lbar, sigma, omega = x

    y = [complex(v) for v in roots(l, lbar)]

    return dict(
        sigma=sigma,
        omega=omega,
        l=l,
        lbar=lbar,
        fugacities=y,
        Lambda=Lamba_CutOff,
        Gs=Gs,
        m0=m0,
        T=T,
        mu=mu,
        Gd=Gd,
        a_S=aS,
        a_V=aV,
        a_D=aD,
    ), x


def solve_point_continuation(T, mu, aS=5,aV=5,aD=5, gv=1e-4, gd=1.0, T0=270.0,
                             warm_start=None, warm_mu=0.0, polyakov=True):
    """Solve at ``mu`` using short, validated chemical-potential steps.

    If ``warm_start`` is None, first obtain a converged solution at mu=0 via
    cold start to establish the initial warm state.
    """
    if warm_start is None:
        # Anchor at mu=0 with cold start, then walk to mu
        anchor_pt, anchor_state = solve_point(T, 0.0, aS,aV,aD, gv=gv,
                                              gd=gd, T0=T0, warm_start=None, polyakov=polyakov)
        if mu == 0.0:
            return anchor_pt, anchor_state
        state_out = anchor_state
        start_mu = 0.0
    else:
        state_out = warm_start
        start_mu = float(warm_mu)

    if mu == start_mu:
        point, state_out = solve_point(T, mu,  aS,aV,aD, gv=gv, gd=gd, T0=T0,
                                       warm_start=state_out, polyakov=polyakov)
        return point, state_out

    distance = abs(mu - start_mu)
    n_steps = max(1, int(np.ceil(distance / (MAX_MU_STEP_OVER_T * T))))
    point = None
    for step_mu in np.linspace(start_mu, mu, n_steps + 1)[1:]:
        point, state_out = solve_point(
            T, step_mu, aS,aV,aD, gv=gv, gd=gd, T0=T0,
            warm_start=state_out, polyakov=polyakov,
        )
    return point, state_out




import matplotlib.pyplot as plt


def main():
    global Lamba_CutOff, Gs, m0, Gv, Gd
    global aS, aV, aD

    parser = argparse.ArgumentParser(
        description=(
            "Scan the non-local NJL/PNJL mean-field gap equations and plot the solution.\n\n"
            "  --scan T : T = linspace(Tmin, Tmax, nT) at mu = 0, with --model NJL or PNJL\n"
            "             (PNJL panels: l, lbar, sigma, omega; NJL panels: sigma, omega).\n"
            "  --scan mu: mu = linspace(mumin, mumax, nmu) at fixed --T, ALWAYS with the\n"
            "             NJL solver (--model is ignored).\n\n"
            "Each point is warm-started from the previous one; points where the solver\n"
            "fails are stored as NaN (and the warm start is reset).\n"
            "Output: an interactive matplotlib window only -- no files are written.\n"
            "Units: T, mu, T0, sigma, omega in MeV."
        ),
        epilog=(
            "examples:\n"
            "  python nonlocal_phaseshift.py --scan T --model PNJL --state 5 --Tmin 10 --Tmax 400 --nT 80\n"
            "  python nonlocal_phaseshift.py --scan T --model NJL --state 6 --gv 0.5\n"
            "  python nonlocal_phaseshift.py --scan mu --T 20 --mumin 0 --mumax 600 --nmu 61\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )

    g = parser.add_argument_group("model / parameters")
    g.add_argument("--model", choices=["NJL", "PNJL"], default="PNJL",
                   help="Gap equations to solve (PNJL: T0 Polyakov potential, "
                        "unknowns l, lbar, sigma, omega; NJL: l=lbar=1). "
                        "Only used for --scan T; --scan mu always uses NJL.")
    g.add_argument("--state", choices=list(variable_map.keys()), default="5",
                   help="Parameter set (Lambda, Gs, m0) from variable_map in "
                        "this file; also the default for --aS/--aV/--aD.")
    g.add_argument("--T0", type=float, default=270,
                   help="Polyakov-loop potential parameter T0 in MeV (PNJL only).")
    g.add_argument("--gv", type=float, default=1.0,
                   help="Vector coupling ratio Gv/Gs.")
    g.add_argument("--gd", type=float, default=1.0,
                   help="Diquark coupling ratio Gd/Gs. Does not enter the "
                        "gap equations solved here; only shown in the title.")
    g.add_argument("--aS", type=int, default=None, metavar="IDX",
                   help="Scalar form-factor index G(p); None = same as --state. "
                        "0=contact (vacuum integral cut at Lambda), "
                        "2,3,4,5=Lorentzian 1/(1+(p/Lambda)^n) with n=20,10,6,4, "
                        "6=Gaussian exp(-p^2/Lambda^2). Lambda/Gs/m0 still come "
                        "from --state, but solve_point validates --aS against "
                        "the variable_map keys, so any value outside "
                        f"{{{','.join(sorted(variable_map))}}} makes every point "
                        "fail (NaN).")
    g.add_argument("--aV", type=int, default=None, metavar="IDX",
                   help="Vector form-factor index V(p); None = same as --state. "
                        "Same index convention as --aS.")
    g.add_argument("--aD", type=int, default=None, metavar="IDX",
                   help="Diquark form-factor index; None = same as --state. "
                        "Passed through but not used by the mean-field gap "
                        "equations.")
    g.add_argument("--scan", choices=["T", "mu"], default="T",
                   help="Scan direction: 'T' (mu=0, --model honoured) or "
                        "'mu' (fixed --T, NJL forced).")

    g = parser.add_argument_group("--scan T  (T scan at mu = 0)")
    g.add_argument("--Tmin", type=float, default=10,
                   help="First temperature in MeV (must be > 0).")
    g.add_argument("--Tmax", type=float, default=500,
                   help="Last temperature in MeV (must be > --Tmin).")
    g.add_argument("--nT", type=int, default=100,
                   help="Number of temperatures, linspace(Tmin, Tmax, nT); >= 2.")

    g = parser.add_argument_group("--scan mu  (mu scan at fixed T, NJL)")
    g.add_argument("--mumin", type=float, default=0,
                   help="First quark chemical potential in MeV (>= 0).")
    g.add_argument("--mumax", type=float, default=500,
                   help="Last quark chemical potential in MeV (> --mumin).")
    g.add_argument("--nmu", type=int, default=100,
                   help="Number of mu points, linspace(mumin, mumax, nmu); >= 2.")
    g.add_argument("--T", type=float, default=0,
                   help="Fixed temperature in MeV for --scan mu (T < 1 MeV "
                        "uses step-function occupations). Ignored for --scan T.")
    g.add_argument("--mu", type=float, default=0,
                   help="Unused (kept for compatibility); --scan T is always "
                        "at mu=0.")

    args = parser.parse_args()

    if args.scan == "T":
        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            raise ValueError("Require nT >= 2 and 0 < Tmin < Tmax.")
    else:
        if args.nmu < 2 or args.mumin < 0 or args.mumax <= args.mumin:
            raise ValueError("Require nmu >= 2 and 0 <= mumin < mumax.")
        # if args.T <= 0:
        #     raise ValueError("T must be positive for a chemical-potential scan.")

    # ---------------------------------------------------------
    # Model parameters
    # ---------------------------------------------------------
    Lamba_CutOff, Gs, m0 = variable_map[args.state]

    aS = args.aS if args.aS is not None else int(args.state)
    aV = args.aV if args.aV is not None else int(args.state)
    aD = args.aD if args.aD is not None else int(args.state)

    Gv = args.gv * Gs
    Gd = args.gd * Gs

    # (0, mu) always uses NJL
    model = args.model if args.scan == "T" else "NJL"
    polyakov = model == "PNJL"

    # ---------------------------------------------------------
    # Scan coordinates
    # ---------------------------------------------------------
    if args.scan == "T":
        grid = np.linspace(args.Tmin, args.Tmax, args.nT)
        fixed_value = 0.0
        xlabel = r"$T$ [MeV]"
        title_coordinate = r"$\mu=0$ MeV"
    else:
        grid = np.linspace(args.mumin, args.mumax, args.nmu)
        fixed_value = args.T
        xlabel = r"$\mu$ [MeV]"
        title_coordinate = rf"$T={args.T}$ MeV"

    print("=" * 55)
    print(f"Scan        : ({'T, 0' if args.scan == 'T' else 'T, mu'})")
    print(f"Model       : {model}")
    print(f"State       : {args.state}")
    print(f"Lambda      : {Lamba_CutOff:.3f} MeV")
    print(f"Gs          : {Gs:.8e} MeV^-2")
    print(f"m0          : {m0:.3f} MeV")
    print(f"Gv/Gs       : {args.gv}")
    print(f"Gd/Gs       : {args.gd}")
    print(f"Points      : {len(grid)}")
    print("=" * 55)

    # ---------------------------------------------------------
    # Temperature / chemical-potential scan
    # ---------------------------------------------------------
    results = {
        "l": [],
        "lbar": [],
        "sigma": [],
        "omega": []
    }

    warm = None

    for i, value in enumerate(grid):

        if args.scan == "T":
            T, mu = value, 0.0
        else:
            T, mu = args.T, value

        print(
            f"\n[{i+1}/{len(grid)}] "
            f"T={T:.2f}, mu={mu:.2f} MeV"
        )

        try:
            point, warm = solve_point(
                T=T,
                mu=mu,
                aS=aS,
                aV=aV,
                aD=aD,
                gv=args.gv,
                gd=args.gd,
                T0=args.T0,
                warm_start=warm,
                polyakov=polyakov
            )

            for key in results:
                results[key].append(point[key])

            print(
                f"  l={point['l']:.6f}, "
                f"lbar={point['lbar']:.6f}, "
                f"sigma={point['sigma']:.6f}, "
                f"omega={point['omega']:.6f}"
            )

        except (RuntimeError, ValueError) as e:

            print(f"WARNING: {e}")

            for key in results:
                results[key].append(np.nan)

            warm = None

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    if polyakov:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        axes = axes.flatten()

        fields = [
            ("l", r"$l$", "royalblue"),
            ("lbar", r"$\bar{l}$", "darkorange"),
            ("sigma", r"$\sigma$ [MeV]", "forestgreen"),
            ("omega", r"$\omega$ [MeV]", "firebrick")
        ]
    else:
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

        fields = [
            ("sigma", r"$\sigma$ [MeV]", "forestgreen"),
            ("omega", r"$\omega$ [MeV]", "firebrick")
        ]

    for ax, (key, label, color) in zip(axes, fields):
        ax.plot(grid, results[key], color=color, linewidth=2)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(xlabel)

    fig.suptitle(
        f"{model} Gap Equations | State={args.state} | "
        f"{title_coordinate} | "
        rf"$G_V/G_s={args.gv}$ | $G_D/G_s={args.gd}$"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
