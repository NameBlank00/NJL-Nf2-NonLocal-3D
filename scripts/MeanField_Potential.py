import matplotlib.pyplot as plt
#!/usr/bin/env python
"""Mean-field gap equations of the non-local 2-colour (P)NJL model.

Library + CLI.

As a library (imported by MF-PhaseDiag.py, MF_EOS.py, Fluc-Pressure.py,
torch_thermo_diquark.py, ...) it provides the parameter sets (variable_map),
form factors, the NJL/PNJL gap-equation constraints, the thermodynamic
potential, number and entropy densities, solve_point / Pot_Sol / Pot_Sol_NJL
and the cached gap-solution helpers (get_gap_cache, get_gap_solution).

As a CLI it solves the gap equations along one line in the (T, mu) plane,
appends new solutions to the cache
    Mean-Field Gap Equations/<model>/GapEquations_state<state>_Gv<gv>.csv
(columns T, mu, sigma, omega, l, lbar), plots the fields and, at every jump
in sigma, the potential along the straight line between the two solutions.
Run ``python MeanField_Potential.py --help`` for the options.

(Because an import precedes this string, Python does not register it as
the module __doc__.)
"""

import argparse
import cmath
import os
import sys
import time

import csv
from math import sqrt, pi, log, exp
import numpy as np
import scipy.integrate
from scipy.optimize import fsolve

# REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.insert(0, os.path.join(REPO, "lib"))


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# NOTE: SU2Diquark (SWIG, built against the dev2 Python) is imported lazily in
# main() — importing it under a different Python (e.g. the torch env) crashes
# the interpreter, and the gap solver / roots here don't need it.

# ----------------------------------------------------------------------------
# Parameter sets (notebook cell 2): state -> (Lambda, Gs, m0)
# ----------------------------------------------------------------------------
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

# Below this temperature PNJL is undefined: a1/b1 contain (T0/T)^n -> inf.
_T_PNJL_MIN = 1.0   # MeV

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
        return 1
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
_GL_N = 128   # nodes per panel; with the Fermi-surface panels this matches 1000 to ~1e-9 (was 1000)
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)

# Fixed panel edges covering the momentum range [0, ND_Integral_Bound]
_PANELS_THERMAL = np.array([0., 30., 80., 150., 300., 500., 700., 1000.,
                             1500., 2500., 5000., 20000.])

def _vac_panels():
    cutoff = DivergentCutOff
    base = np.array([
        0., 30., 80., 150., 300., 500., 700., 1000.,
        1500., 2500., 5000., 20000.
    ])
    panels = base[base < cutoff]
    return np.unique(np.append(panels, cutoff))


# Nodes/weights of a panel set, concatenated over all panels, keyed by the
# panel edges. One call of the integrand on all nodes replaces one call per
# panel (same nodes and weights, so the same quadrature rule).
_NODE_CACHE = {}
_NODE_CACHE_MAX = 32   # panel sets with a Fermi breakpoint change every iteration


def _panel_nodes(panels):
    key = (_GL_N, tuple(float(v) for v in panels))
    hit = _NODE_CACHE.get(key)
    if hit is not None:
        return hit
    a = np.asarray(panels[:-1], dtype=float)[:, None]
    b = np.asarray(panels[1:], dtype=float)[:, None]
    half = 0.5 * (b - a)
    pts = (0.5 * (a + b) + half * _gl_x[None, :]).ravel()
    wts = (half * _gl_w[None, :]).ravel()
    pts.flags.writeable = False
    wts.flags.writeable = False
    if len(_NODE_CACHE) >= _NODE_CACHE_MAX:
        _NODE_CACHE.clear()
        _FF_CACHE.clear()
    _NODE_CACHE[key] = (pts, wts)
    return pts, wts


def _gl_panels(func_vec, panels):
    """Gauss-Legendre quadrature on each [a,b] sub-interval; sum over panels.

    func_vec must accept a 1-D numpy array and return an array of the same size.
    It is called once, on the nodes of all panels together.
    """
    pts, wts = _panel_nodes(panels)
    return float(np.dot(wts, func_vec(pts)))


def _add_breakpoint(panels, pf, T=None):
    """Insert panel boundaries around the Fermi momentum pf.

    Always pf and pf +- 15 MeV. With T given (and below 15 MeV) also
    pf +- T, 3T, 8T, so that at low T the Fermi step of width ~T sits in
    narrow panels and is resolved with few nodes per panel.
    """
    if pf is None or pf <= 0 or pf >= panels[-1]:
        return panels
    d = [15.0]
    if T is not None and T > 0:
        d += [k * T for k in (1.0, 3.0, 8.0) if k * T < 15.0]
    extra = [pf] + [pf + s * v for v in d for s in (-1.0, 1.0)]
    extra = np.clip(np.array(extra), 0.0, panels[-1])
    return np.unique(np.concatenate([panels, extra]))


# Fermi momentum: root of p^2 + M(p)^2 = mu_p(p)^2 with the momentum-
# dependent mass and chemical potential of the non-local model,
#   M(p) = m0 + o G(p),   mu_p(p) = mu_eff + w (1 - V(p))   (V(0) = 1).
# (For the antiquark branch call with -mu_eff and -w.) Cached because the
# same (mu_eff, o, w) is used by every constraint of one solver iteration.
_PF_CACHE = {}
_PF_GRID = np.linspace(0.0, 1.0, 257)


def _fermi_momentum(mu_eff, o, w=0.0):
    key = (mu_eff, o, w, aS, aV, Lamba_CutOff, m0)
    hit = _PF_CACHE.get(key)
    if hit is not None:
        return hit
    M0 = m0 + o
    if mu_eff**2 <= M0**2:                    # no Fermi sea: old fallback
        pf = max(0.0, abs(mu_eff))
    else:
        def g(p):
            p = np.asarray(p, dtype=float)
            Gp = form_factor(aS, p, Lamba_CutOff)
            Vp = form_factor(aV, p, Lamba_CutOff)
            mp = mu_eff + w * (1.0 - Vp)
            return mp * mp - p * p - (m0 + o * Gp) ** 2
        p_hi = abs(mu_eff) + 2.0 * abs(w) + 1.0
        grid = _PF_GRID * p_hi
        gv = g(grid)
        neg = np.nonzero(gv <= 0.0)[0]
        if len(neg) == 0:                     # should not happen; old estimate
            pf = sqrt(mu_eff**2 - M0**2)
        else:
            j = int(neg[0])
            lo, hi = grid[j - 1], grid[j]
            glo = gv[j - 1]
            for _ in range(60):               # bisection to ~1e-12 MeV
                mid = 0.5 * (lo + hi)
                gm = float(g(np.array([mid]))[0])
                if (gm > 0.0) == (glo > 0.0):
                    lo, glo = mid, gm
                else:
                    hi = mid
                if hi - lo < 1e-10:
                    break
            pf = 0.5 * (lo + hi)
    if len(_PF_CACHE) > 256:
        _PF_CACHE.clear()
    _PF_CACHE[key] = pf
    return pf


# Vectorized form-factor helpers (work on numpy arrays).
# On cached quadrature nodes the result is cached too (keyed by the node
# array, the form-factor mode and the cutoff): the nodes repeat for every
# fsolve iteration, so the form factor is computed once per panel set.
_FF_CACHE = {}


def _ff_cached(a, p):
    if isinstance(p, np.ndarray) and not p.flags.writeable:
        key = (id(p), a, Lamba_CutOff)
        hit = _FF_CACHE.get(key)
        if hit is not None and hit[0] is p:
            return hit[1]
        val = form_factor(a, p, Lamba_CutOff)
        if isinstance(val, np.ndarray):
            val.flags.writeable = False
        _FF_CACHE[key] = (p, val)
        return val
    return form_factor(a, p, Lamba_CutOff)


def _G_vec(p):
    return _ff_cached(aS, p)


def _V_vec(p):
    return _ff_cached(aV, p)


def _M_vec(p, o):
    return m0 + o * _G_vec(p)


def _Ep_vec(p, o):
    return np.sqrt(p**2 + _M_vec(p, o)**2)


def _Mu_vec(p, mu, w):
    return mu - w * _V_vec(p)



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



###########################################################################
##########################################################################
    #   #   ####    #
    ##  #      #    #
    # # #      #    #
    #  ##   #  #    #
    #   #    ##     #####
##########################################################################
##########################################################################
# ----------------------------------------------------------------------------
# NJL gap-equation constraints — GL quadrature versions (no Polyakov loop)
# x = [o, w]
# ----------------------------------------------------------------------------

def _get_vac_mesh():
    return np.linspace(0.0, DivergentCutOff, 20)


def _get_thermal_mesh(mu_eff=None, sigma=None, w=0.0, T=None):
    """GL panel edges for thermal integrals.

    FIX 2: At T=0 the Fermi surface is a sharp step; GL quadrature on a panel
    that straddles it returns the wrong integral. When mu_eff and sigma are
    supplied the Fermi momentum is estimated and a tight breakpoint cluster is
    inserted so each panel lies entirely on one side of the step.
    """
    base = np.linspace(0.0, ND_Integral_Bound, 20)
    if mu_eff is None or sigma is None:
        return base
    pf = _fermi_momentum(mu_eff, sigma, w)
    return _add_breakpoint(base, pf, T)


def fermi_distributions(Ep, mu_p, T):
    if T < 1e-10:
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
    # FIX 2: pass Fermi-surface hint so mesh brackets the step at T=0
    th_mesh = _get_thermal_mesh(mu_eff=mu - w, sigma=o, w=w, T=T)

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
    # FIX 2: pass Fermi-surface hint so mesh brackets the step at T=0
    mesh = _get_thermal_mesh(mu_eff=mu - w, sigma=o, w=w, T=T)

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
    # FIX 2: pass Fermi-surface hint so mesh brackets the step at T=0
    th_mesh = _get_thermal_mesh(mu_eff=mu - w, sigma=o, w=w, T=T)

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

    # FIX 1: compute Q exactly once; the original code assigned Q twice,
    # making the T=0 branch unreachable (the T>=1.0 branch always overwrote it).
    vac_integral = _gl_panels(vac_q, vac_mesh)
    therm_integral = _gl_panels(thermal, th_mesh)

    if T >= 1.0:
        # Standard thermodynamic identity: Omega_q ~ T * log(1 + exp(...))
        Q = vac_integral + T * therm_integral
    else:
        # At T=0 the thermal term is already in energy units (no T prefactor);
        # the integrand returns max(mu_p - Ep, 0) which integrates to kinetic
        # energy of the filled Fermi sea directly.
        Q = vac_integral + therm_integral

    return C - 2 * Nf * Nc * (4 * pi / (2 * pi)**3) * Q


def Number_Density_NJL(x, T, mu):
    o, w = float(x[0]), float(x[1])
    th_mesh = _get_thermal_mesh(mu_eff=mu - w, sigma=o, w=w, T=T)

    def integrand(p):
        Gp = _G_vec(p)
        Vp = _V_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)
        mu_p = mu - w * Vp

        # Same T < 1.0 convention as Potential_NJL: sharp Fermi surface
        fp, fm = fermi_distributions(Ep_, mu_p, T if T >= 1.0 else 0.0)

        return p**2 * (fp - fm)

    return 2 * Nf * Nc * (4 * pi / (2 * pi)**3) * _gl_panels(integrand, th_mesh)


def Entropy_Density_NJL(x, T, mu):
    o, w = float(x[0]), float(x[1])

    # Same T < 1.0 convention as Potential_NJL: T = 0, no entropy
    if T < 1.0:
        return 0.0

    th_mesh = _get_thermal_mesh(mu_eff=mu - w, sigma=o, w=w, T=T)

    def integrand(p):
        Gp = _G_vec(p)
        Vp = _V_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)
        mu_p = mu - w * Vp

        xp = (Ep_ - mu_p) / T
        xm = (Ep_ + mu_p) / T

        term_p = np.logaddexp(0.0, -xp)
        term_m = np.logaddexp(0.0, -xm)

        fp, fm = fermi_distributions(Ep_, mu_p, T)

        return p**2 * (term_p + term_m + xp * fp + xm * fm)

    return 2 * Nf * Nc * (4 * pi / (2 * pi)**3) * _gl_panels(integrand, th_mesh)

# def Pot_Sol_NJL(T, mu, a1=5, a2=5, a3=5, warm_start=None):

#     global aS, aV, aD, DivergentCutOff

#     aS = a1
#     aV = a2
#     aD = a3

#     DivergentCutOff = Lamba_CutOff if aS == 0 else 20000.0

#     def system(x):
#         return np.array([
#             m_constraint_NJL(x, T, mu),
#             mu_star_constraint_NJL(x, T, mu)
#         ], dtype=float)

#     # --------------------------------------------------
#     # Initial guesses
#     # --------------------------------------------------

#     guesses = []

#     if warm_start is not None:

#         ws = np.asarray(warm_start, dtype=float)

#         if ws.size == 4:
#             ws = ws[2:]

#         if ws.size == 2 and np.all(np.isfinite(ws)):
#             guesses.append(ws.copy())

#     guesses += [
#         np.array([300., 0.]),
#         np.array([200., 0.]),
#         np.array([100., 0.]),
#         np.array([50., 0.]),
#         np.array([1., 0.]),


#         np.array([300., mu/5]),
#         np.array([200., mu/5]),
#         np.array([100., mu/5]),
#         np.array([50., mu/5]),
#         np.array([1., mu/5]),


#         np.array([300., mu/2]),
#         np.array([200., mu/2]),
#         np.array([100., mu/2]),
#         np.array([50., mu/2]),
#         np.array([1., mu/2]),


#         np.array([300., mu]),
#         np.array([200., mu]),
#         np.array([100., mu]),
#         np.array([50., mu]),
#         np.array([1., mu]),
#     ]

#     # --------------------------------------------------
#     # Solve the gap equations
#     # --------------------------------------------------

#     solutions = []

#     for guess in guesses:

#         try:

#             sol, info, ier, msg = fsolve(
#                 system,
#                 guess,
#                 xtol=1e-11,
#                 maxfev=20000,
#                 full_output=True
#             )

#             # Check numerical validity
#             if not np.all(np.isfinite(sol)):
#                 continue

#             residual = np.linalg.norm(system(sol))

#             if not np.isfinite(residual):
#                 continue

#             if residual > SOLVER_TOL:
#                 continue

#             # --------------------------------------------------
#             # Remove duplicate solutions
#             # --------------------------------------------------

#             duplicate = False

#             for existing in solutions:

#                 if np.linalg.norm(sol - existing) < 1e-5:
#                     duplicate = True
#                     break

#             if not duplicate:
#                 solutions.append(sol.copy())

#         except (ValueError, FloatingPointError, OverflowError):
#             continue

#     # --------------------------------------------------
#     # No converged solution
#     # --------------------------------------------------

#     if len(solutions) == 0:

#         raise RuntimeError(
#             f"NJL gap solve failed at T={T:g}, mu={mu:g}"
#         )

#     # --------------------------------------------------
#     # Calculate thermodynamic potential
#     # --------------------------------------------------

#     potentials = []

#     for sol in solutions:

#         omega_pot = Potential_NJL(sol, T, mu)

#         if not np.isfinite(omega_pot):
#             potentials.append(np.inf)
#         else:
#             potentials.append(omega_pot)

#     # --------------------------------------------------
#     # Select global minimum
#     # --------------------------------------------------

#     min_idx = int(np.argmin(potentials))

#     if not np.isfinite(potentials[min_idx]):
#         raise RuntimeError(
#             f"All NJL solutions have invalid potentials at "
#             f"T={T:g}, mu={mu:g}"
#         )

#     sigma, omega = solutions[min_idx]

#     for i, sol in enumerate(solutions):
#         print(
#             f"Solution {i}: "
#             f"sigma={sol[0]:.8f}, "
#             f"omega={sol[1]:.8f}, "
#             f"Omega={potentials[i]:.12e}"
#     )


#     return np.array([1.0, 1.0, sigma, omega])

# def Pot_Sol_NJL(T, mu, a1=5, a2=5, a3=5,
#                 warm_start=None, return_all=False):

#     global aS, aV, aD, DivergentCutOff

#     from scipy.optimize import fsolve

#     aS, aV, aD = a1, a2, a3

#     DivergentCutOff = Lamba_CutOff if aS == 0 else 20000.0

#     # --------------------------------------------------
#     # Gap equations
#     # --------------------------------------------------

#     def system(x):

#         return np.array([
#             m_constraint_NJL(x, T, mu),
#             mu_star_constraint_NJL(x, T, mu)
#         ], dtype=float)

#     # --------------------------------------------------
#     # Initial guesses
#     # --------------------------------------------------

#     guesses = []

#     if warm_start is not None:

#         ws = np.asarray(warm_start, dtype=float)

#         if ws.shape == (4,):
#             ws = ws[2:]

#         elif ws.ndim == 2 and ws.shape[1] == 2:
#             guesses.extend(ws)

#             ws = None

#         if ws is not None and ws.shape == (2,):
#             guesses.append(ws)

#     # Two competing chiral branches
#     guesses.extend([
#         np.array([300., mu/2]),
#         np.array([1., mu/2])
#     ])

#     # --------------------------------------------------
#     # Numerical scaling
#     # --------------------------------------------------

#     diag = np.array([
#         1.0 / 300.0,
#         1.0 / max(abs(mu), 100.0)
#     ])

#     solutions = []

#     # --------------------------------------------------
#     # Fast root finder
#     # --------------------------------------------------

#     def try_solve(guess):

#         try:

#             sol, info, ier, msg = fsolve(
#                 system,
#                 guess,
#                 xtol=1e-10,
#                 maxfev=1500,
#                 diag=diag,
#                 full_output=True
#             )

#             if ier != 1:
#                 return

#             if not np.all(np.isfinite(sol)):
#                 return

#             residual = np.linalg.norm(system(sol))

#             if residual > SOLVER_TOL:
#                 return

#             # Duplicate elimination
#             for old in solutions:

#                 if np.linalg.norm(
#                     (sol - old) * np.array([1/300, 1/100])
#                 ) < 1e-6:

#                     return

#             solutions.append(sol.copy())

#         except (ValueError, FloatingPointError, OverflowError):
#             return

#     # --------------------------------------------------
#     # Primary search
#     # --------------------------------------------------

#     for guess in guesses:
#         try_solve(guess)

#     # --------------------------------------------------
#     # Adaptive fallback
#     # Only used when fewer than two branches are found
#     # --------------------------------------------------

#     if len(solutions) < 2:

#         fallback = [
#             [200., 0.],
#             [100., mu],
#             [50., mu/2],
#             [300., mu],
#         ]

#         for guess in fallback:

#             try_solve(np.asarray(guess))

#             if len(solutions) >= 2:
#                 break

#     # --------------------------------------------------
#     # Check
#     # --------------------------------------------------

#     if len(solutions) == 0:

#         raise RuntimeError(
#             f"NJL solver failed: T={T:g}, mu={mu:g}"
#         )

#     # --------------------------------------------------
#     # Thermodynamic potential
#     # --------------------------------------------------

#     potentials = np.array([
#         Potential_NJL(sol, T, mu)
#         for sol in solutions
#     ])

#     valid = np.isfinite(potentials)

#     if not np.any(valid):

#         raise RuntimeError("All NJL potentials are invalid.")

#     potentials[~valid] = np.inf

#     # --------------------------------------------------
#     # Global minimum
#     # --------------------------------------------------

#     idx = np.argmin(potentials)

#     sigma, omega = solutions[idx]

#     result = np.array([1., 1., sigma, omega])

#     if return_all:

#         return result, solutions, potentials

#     return result


def Pot_Sol_NJL(T, mu, a1=5, a2=5, a3=5, warm_start=None):
    global aS, aV, aD, DivergentCutOff
 
    aS = a1
    aV = a2
    aD = a3
    DivergentCutOff = Lamba_CutOff if aS == 0 else ND_Integral_Bound
 
    diag = np.array([1.0 / 300.0, 1.0 / max(abs(mu), 100.0)])
 
    def system(x):
        return np.array([
            m_constraint_NJL(x, T, mu),
            mu_star_constraint_NJL(x, T, mu),
        ], dtype=float)
 
    def try_solve(guess):
        try:
            sol, _, ier, _ = fsolve(
                system, np.asarray(guess, dtype=float),
                xtol=1e-10, maxfev=2000, diag=diag, full_output=True
            )
            if ier == 1 and np.linalg.norm(system(sol)) < SOLVER_TOL:
                return sol
        except Exception:
            pass
        return None
 
    def add_if_new(sol, solutions):
        for old in solutions:
            if np.linalg.norm((sol - old) * np.array([1/300., 1/100.])) < 1e-4:
                return
        solutions.append(sol.copy())
 
    solutions = []
 
    # --- Fast path: warm start + one rival branch (2 solves) ---
    if warm_start is not None:
        ws = np.asarray(warm_start, dtype=float)
        ws = ws[2:] if len(ws) == 4 else ws
        sol = try_solve(ws)
        if sol is not None:
            add_if_new(sol, solutions)
            # Try the competing phase
            rival = np.array([1.0 if sol[0] > 150 else 300.0, sol[1]])
            sol2 = try_solve(rival)
            if sol2 is not None:
                add_if_new(sol2, solutions)
 
    # --- Cold path: warm start failed or missing ---
    if len(solutions) == 0:
        for guess in [
            [300., 0.],
            [1.,   0.],
            [300., mu],
            [1.,   mu],
            [50.,  mu / 2.],
        ]:
            sol = try_solve(guess)
            if sol is not None:
                add_if_new(sol, solutions)
            if len(solutions) >= 2:
                break
 
    if len(solutions) == 0:
        raise RuntimeError(f"NJL gap solve did not converge at T={T:g}, mu={mu:g}")
 
    if len(solutions) == 1:
        return np.array([1., 1., solutions[0][0], solutions[0][1]])
 
    potentials = [Potential_NJL(s, T, mu) for s in solutions]
    best = solutions[int(np.argmin(potentials))]
    return np.array([1., 1., best[0], best[1]])



###########################################################################
##########################################################################
    ####    #   #   ####    #
    #   #   ##  #      #    #
    ####    # # #      #    #
    #       #  ##   #  #    #
    #       #   #    ##     #####
##########################################################################
##########################################################################


# Vectorized Polyakov-loop occupation helpers. One exponential y = exp(-|x|)
# serves both branches: for x >= 0 the formulas use y = exp(-x); for x < 0
# numerator and denominator are divided by exp(-3x), which gives the same
# polynomials in yi = exp(x) = y. Never overflows.
def _poly_parts(x):
    y = np.exp(-np.abs(x))
    y2 = y * y
    return x >= 0.0, y, y2, y2 * y


def _fp_vec(x, l, lbar):
    """Vectorized fp: x = (Ep - mu_eff)/T array. Returns array in [0,1].

    Call only for T >= _T_PNJL_MIN; division by T is the caller's responsibility.
    """
    pos, y, y2, y3 = _poly_parts(x)
    num = np.where(pos, l*y + 2.0*lbar*y2 + y3, l*y2 + 2.0*lbar*y + 1.0)
    den = np.where(pos, 1.0 + 3.0*l*y + 3.0*lbar*y2 + y3,
                   y3 + 3.0*l*y2 + 3.0*lbar*y + 1.0)
    return num / den


def _fm_vec(x_neg, l, lbar):
    """fm at -mu_eff: x_neg = (Ep + mu_eff)/T (always > 0 for physical mu)."""
    return _fp_vec(x_neg, lbar, l)


def _exp_over_zp_vec(x, l, lbar):
    """3*exp(-x)/zp(x) vectorized. x = (Ep - mu_eff)/T."""
    pos, y, y2, y3 = _poly_parts(x)
    num = np.where(pos, 3.0*y, 3.0*y2)
    den = np.where(pos, 1.0 + 3.0*l*y + 3.0*lbar*y2 + y3,
                   y3 + 3.0*l*y2 + 3.0*lbar*y + 1.0)
    return num / den


def _exp2_over_zm_vec(x, l, lbar):
    """3*exp(-2x)/zm(x) vectorized. x = (Ep + mu_eff)/T (any sign)."""
    pos, y, y2, y3 = _poly_parts(x)
    num = np.where(pos, 3.0*y2, 3.0*y)
    den = np.where(pos, 1.0 + 3.0*lbar*y + 3.0*l*y2 + y3,
                   y3 + 3.0*lbar*y2 + 3.0*l*y + 1.0)
    return num / den


def _log_zp_vec(x, l, lbar):
    """log(zp) vectorized. x = (Ep - mu_eff)/T."""
    pos, y, y2, y3 = _poly_parts(x)
    den = np.where(pos, 1.0 + 3.0*l*y + 3.0*lbar*y2 + y3,
                   y3 + 3.0*l*y2 + 3.0*lbar*y + 1.0)
    return np.where(pos, 0.0, -3.0*x) + np.log(den)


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
def _pf(T, mu_eff, o, w=0.0):
    """Fermi momentum for the dynamic GL panel breakpoint (see
    _fermi_momentum; w is the vector field, sign-flipped with mu_eff for the
    antiquark branch)."""
    return _fermi_momentum(mu_eff, o, w)


def m_constraint_PNJL(x, T, mu, T0=270):
    assert T >= _T_PNJL_MIN, f"PNJL constraints called at T={T} < {_T_PNJL_MIN}"
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    mu_eff = mu - w   # w~0 approx
    pf = _pf(T, mu_eff, o, w)
    panels_th = _add_breakpoint(_PANELS_THERMAL, pf, T)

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
    assert T >= _T_PNJL_MIN, f"PNJL constraints called at T={T} < {_T_PNJL_MIN}"
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    mu_eff = mu - w
    pf = _pf(T, mu_eff, o, w)
    panels = _add_breakpoint(_PANELS_THERMAL, pf, T)

    def integrand(p):
        Vp = _V_vec(p); Gp = _G_vec(p); Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2); mu_p = mu - w * Vp
        xp = (Ep_ - mu_p) / T; xm = (Ep_ + mu_p) / T
        return p**2 * Vp * (_fp_vec(xp, l, lbar) - _fm_vec(xm, l, lbar))

    C = _gl_panels(integrand, panels)
    return w - 4 * Nf * Nc * Gv / ((2 * pi)**3) * 4 * pi * C


def l_constraint_PNJL(x, T, mu, T0=270):
    assert T >= _T_PNJL_MIN, f"PNJL constraints called at T={T} < {_T_PNJL_MIN}"
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    pf = _pf(T, mu - w, o, w)
    panels = _add_breakpoint(_PANELS_THERMAL, pf, T)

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
    assert T >= _T_PNJL_MIN, f"PNJL constraints called at T={T} < {_T_PNJL_MIN}"
    l, lbar, o, w = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    pf = _pf(T, -(mu - w), o, -w)
    panels = _add_breakpoint(_PANELS_THERMAL, pf, T)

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
    pf = _pf(T, mu_eff, o, w)
    panels = _add_breakpoint(_PANELS_THERMAL, pf, T)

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
# def Pot_Sol(T, mu, T0=270, a1=5, a2=5, a3=5, warm_start=None):
#     global aS, aV, aD, DivergentCutOff

#     aS = a1
#     aV = a2
#     aD = a3

#     if aS == 0:
#         DivergentCutOff = Lamba_CutOff
#     else:
#         DivergentCutOff = 20000.0

#     def system(x):
#         return [
#             m_constraint_PNJL(x, T, mu, T0),
#             mu_star_constraint_PNJL(x, T, mu, T0),
#             l_constraint_PNJL(x, T, mu, T0),
#             lbar_constraint_PNJL(x, T, mu, T0),
#         ]

#     guesses = [
#         [0.5, 0.5, 300, 0],    # broken, confined
#         [0.5, 0.5, 50,  0],    # intermediate
#         [0.5, 0.5, 1,   0],    # restored
#         [0.0, 0.0, 300, 0],    # broken, fully confined
#         [0.99,0.99,300, 0],    # broken, deconfined
#         [0.99,0.99,1,   mu],   # restored, deconfined
#     ]
#     if warm_start is not None:
#         guesses = [np.asarray(warm_start, dtype=float).tolist()] + guesses

#     solutions, residuals, potentials = [], [], []

#     for i, guess in enumerate(guesses):
#         sol, info, ier, msg = fsolve(system, guess, xtol=1e-12, maxfev=50000, full_output=True)

#         sol[0] = np.clip(sol[0], 0, 1)
#         sol[1] = np.clip(sol[1], 0, 1)
#         sol[2] = np.clip(sol[2], -m0, 350)
#         sol[3] = np.clip(sol[3], 0, mu + 0.1)

#         res = np.linalg.norm(system(sol))
#         omega = Potential_PNJL(sol, T, mu, T0)

#         solutions.append(sol)
#         residuals.append(res)
#         potentials.append(omega)

#     converged = [i for i, r in enumerate(residuals) if r < SOLVER_TOL]

#     if len(converged) == 0:
#         best_idx = int(np.argmin(residuals))
#         raise RuntimeError(
#             f"PNJL gap solve did not converge at T={T:g}, mu={mu:g}; "
#             f"best residual={residuals[best_idx]:.3e}, "
#             f"solution={solutions[best_idx]}"
#         )
#     if len(converged) == 1:
#         return solutions[converged[0]]
#     min_idx = converged[int(np.argmin([potentials[i] for i in converged]))]
#     return solutions[min_idx]

# def Pot_Sol(T, mu, T0=270, a1=5, a2=5, a3=5,
#                  warm_start=None, scan="T"):

#     global aS, aV, aD, DivergentCutOff

#     aS, aV, aD = a1, a2, a3

#     DivergentCutOff = Lamba_CutOff if aS == 0 else 20000.0

#     def system(x):
#         return [
#             m_constraint_PNJL(x, T, mu, T0),
#             mu_star_constraint_PNJL(x, T, mu, T0),
#             l_constraint_PNJL(x, T, mu, T0),
#             lbar_constraint_PNJL(x, T, mu, T0),
#         ]

#     def solve(guess, xtol=1e-12, maxfev=50000):
#         sol, info, ier, msg = fsolve(
#             system,
#             np.asarray(guess, dtype=float),
#             xtol=xtol,
#             maxfev=maxfev,
#             full_output=True
#         )
#         sol[0] = np.clip(sol[0], 0, 1)
#         sol[1] = np.clip(sol[1], 0, 1)
#         sol[2] = np.clip(sol[2], -m0, 350)
#         sol[3] = np.clip(sol[3], 0, mu + 0.1)
#         if ier == 1 and np.linalg.norm(info['fvec']) < SOLVER_TOL:
#             return sol
#         return None

#     # ==================================================
#     # TEMPERATURE SCAN: fixed mu, vary T
#     # ==================================================

#     if scan == "T":

#         if warm_start is not None:
#             ws = np.asarray(warm_start, dtype=float)
#             if ws.size == 4:
#                 pass              # already full 4-vec
#             elif ws.size != 4:
#                 ws = None         # unusable, fall through to guesses
#             if ws is not None:
#                 sol = solve(ws)
#                 if sol is not None:
#                     return sol

#         guesses = [
#             [0.5,  0.5,  300., 0.],
#             [0.5,  0.5,  50.,  0.],
#             [0.5,  0.5,  1.,   0.],
#             [0.0,  0.0,  300., 0.],
#             [0.99, 0.99, 300., 0.],
#             [0.99, 0.99, 1.,   mu],
#         ]

#         solutions = []
#         potentials = []

#         for guess in guesses:
#             sol = solve(guess)
#             if sol is None:
#                 continue
#             if any(
#                 np.linalg.norm(sol - old) < 1e-5
#                 for old in solutions
#             ):
#                 continue
#             solutions.append(sol)
#             potentials.append(Potential_PNJL(sol, T, mu, T0))

#         if not solutions:
#             raise RuntimeError(
#                 f"PNJL gap solve did not converge at T={T:g}, mu={mu:g}"
#             )

#         return solutions[np.argmin(potentials)]

#     # ==================================================
#     # CHEMICAL POTENTIAL SCAN: fixed T, vary mu
#     # ==================================================

#     elif scan == "mu":

#         diag = np.array([
#             1.0,                          # l       in [0,1]
#             1.0,                          # lbar    in [0,1]
#             1.0 / 300.0,                  # sigma   in [0,350]
#             1.0 / max(abs(mu), 100.0)     # omega   scales with mu
#         ])

#         def solve_mu(guess):
#             try:
#                 sol, info, ier, msg = fsolve(
#                     system,
#                     np.asarray(guess, dtype=float),
#                     xtol=1e-10,
#                     maxfev=2000,
#                     diag=diag,
#                     full_output=True
#                 )
#                 sol[0] = np.clip(sol[0], 0, 1)
#                 sol[1] = np.clip(sol[1], 0, 1)
#                 sol[2] = np.clip(sol[2], -m0, 350)
#                 sol[3] = np.clip(sol[3], 0, mu + 0.1)
#                 if ier == 1 and np.linalg.norm(info['fvec']) < SOLVER_TOL:
#                     return sol
#             except Exception:
#                 pass
#             return None

#         solutions = []

#         if warm_start is not None:
#             ws = np.asarray(warm_start, dtype=float)
#             if ws.size == 4:
#                 sol = solve_mu(ws)
#                 if sol is not None:
#                     solutions.append(sol)

#                     # probe the rival phase: flip l/lbar and sigma
#                     rival = np.array([
#                         1.0 - sol[0],
#                         1.0 - sol[1],
#                         1.0 if sol[2] > 150 else 300.0,
#                         sol[3]
#                     ])
#                     sol2 = solve_mu(rival)
#                     if sol2 is not None:
#                         if np.linalg.norm((sol2 - sol) * diag) > 1e-4:
#                             solutions.append(sol2)

#         if len(solutions) == 0:
#             guesses = [
#                 [0.5,  0.5,  300., 0.],
#                 [0.5,  0.5,  1.,   0.],
#                 [0.99, 0.99, 300., mu],
#                 [0.0,  0.0,  1.,   mu],
#                 [0.5,  0.5,  50.,  mu / 2.],
#             ]
#             for guess in guesses:
#                 sol = solve_mu(guess)
#                 if sol is not None:
#                     solutions.append(sol)
#                 if len(solutions) >= 2:
#                     break

#         if len(solutions) == 0:
#             raise RuntimeError(
#                 f"PNJL gap solve did not converge at T={T:g}, mu={mu:g}"
#             )

#         if len(solutions) == 1:
#             best = solutions[0]
#         else:
#             potentials = [Potential_PNJL(s, T, mu, T0) for s in solutions]
#             best = solutions[np.argmin(potentials)]

#         return best

#     else:
#         raise ValueError("scan must be 'T' or 'mu'")


# Drop-in replacement for Pot_Sol in MeanField_Potential.py.
# Replace the whole existing `def Pot_Sol(...)` (both scan branches)
# with this function. It follows the same strategy as Pot_Sol_NJL:
#
#   1. warm start, then one solve for the rival chiral branch
#   2. if that gives nothing, a short list of cold guesses
#   3. duplicates removed, lowest thermodynamic potential wins


def Pot_Sol(T, mu, T0=270, a1=5, a2=5, a3=5,
            warm_start=None, scan=None):
    """PNJL gap solver. x = [l, lbar, sigma, omega].

    `scan` is accepted only so older calls keep working; it is ignored.
    """
    global aS, aV, aD, DivergentCutOff

    aS = a1
    aV = a2
    aD = a3
    DivergentCutOff = Lamba_CutOff if aS == 0 else ND_Integral_Bound

    diag = np.array([
        1.0,                          # l
        1.0,                          # lbar
        1.0 / 300.0,                  # sigma
        1.0 / max(abs(mu), 100.0),    # omega
    ])

    def system(x):
        return np.array([
            m_constraint_PNJL(x, T, mu, T0),
            mu_star_constraint_PNJL(x, T, mu, T0),
            l_constraint_PNJL(x, T, mu, T0),
            lbar_constraint_PNJL(x, T, mu, T0),
        ], dtype=float)

    def try_solve(guess):
        try:
            sol, _, ier, _ = fsolve(
                system, np.asarray(guess, dtype=float),
                xtol=1e-10, maxfev=2000, diag=diag, full_output=True
            )
            if ier != 1:
                return None

            # Keep the solution in the physical domain ...
            sol[0] = np.clip(sol[0], 0, 1)
            sol[1] = np.clip(sol[1], 0, 1)
            sol[2] = np.clip(sol[2], -m0, 350)
            sol[3] = np.clip(sol[3], 0, mu + 0.1)

            # ... and test the residual of what is actually returned.
            if np.linalg.norm(system(sol)) < SOLVER_TOL:
                return sol
        except Exception:
            pass
        return None

    def add_if_new(sol, solutions):
        for old in solutions:
            if np.linalg.norm((sol - old) * diag) < 1e-4:
                return
        solutions.append(sol.copy())

    def potential(sol):
        try:
            value = Potential_PNJL(sol, T, mu, T0)
            return value if np.isfinite(value) else np.inf
        except Exception:
            return np.inf

    solutions = []

    # --- Fast path: warm start + one rival branch (2 solves) ---
    if warm_start is not None:
        ws = np.asarray(warm_start, dtype=float)
        if ws.size == 4 and np.all(np.isfinite(ws)):
            sol = try_solve(ws)
            if sol is not None:
                add_if_new(sol, solutions)
                # Try the competing chiral phase at the same l, lbar, omega
                rival = np.array([
                    sol[0],
                    sol[1],
                    1.0 if sol[2] > 150 else 300.0,
                    sol[3],
                ])
                sol2 = try_solve(rival)
                if sol2 is not None:
                    add_if_new(sol2, solutions)

    # --- Cold path: warm start failed or missing ---
    if len(solutions) == 0:
        for guess in [
            [0.5,  0.5,  300., 0.],
            [0.5,  0.5,  1.,   0.],
            [0.99, 0.99, 300., 0.],
            [0.99, 0.99, 1.,   mu],
            [0.0,  0.0,  300., 0.],
            [0.5,  0.5,  50.,  mu / 2.],
        ]:
            sol = try_solve(guess)
            if sol is not None:
                add_if_new(sol, solutions)
            if len(solutions) >= 2:
                break

    if len(solutions) == 0:
        raise RuntimeError(
            f"PNJL gap solve did not converge at T={T:g}, mu={mu:g}"
        )

    if len(solutions) == 1:
        return solutions[0]

    potentials = [potential(s) for s in solutions]

    if not np.any(np.isfinite(potentials)):
        raise RuntimeError(
            f"All PNJL solutions have invalid potentials at "
            f"T={T:g}, mu={mu:g}"
        )

    return solutions[int(np.argmin(potentials))]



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



def Number_Density_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = map(float, x)

    mu_eff = mu - w

    def integrand(p):
        Gp = _G_vec(p)
        Mp = m0 + o * Gp
        Ep_ = np.sqrt(p**2 + Mp**2)

        mu_p = mu - w * _V_vec(p)

        xp = (Ep_ - mu_p) / T
        xm = (Ep_ + mu_p) / T

        fp = _fp_vec(xp, l, lbar)
        fm = _fm_vec(xm, l, lbar)

        return p**2 * (fp - fm)

    panels = _add_breakpoint(_PANELS_THERMAL, _pf(T, mu_eff, o, w), T)
    return (3 * Nf / pi**2) * _gl_panels(integrand, panels)


def Entropy_Density_PNJL(x, T, mu, T0=270):
    l, lbar, o, w = map(float, x)

    a = a1(T, T0)
    b = b1(T, T0)

    ap = 2.47*T0/T**2 - 30.44*T0**2/T**3
    bp = 5.25*T0**3/T**4

    H = (1 - 6*lbar*l
         + 4*(lbar**3 + l**3)
         - 3*(lbar*l)**2)

    U = -0.5*a*lbar*l + b*np.log(H)

    UT = -0.5*ap*lbar*l + bp*np.log(H)

    s_PL = -4*T**3*U - T**4*UT

    def integrand(p):
        Gp = _G_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p**2 + Mp**2)

        mu_p = mu - w*_V_vec(p)

        xp = (Ep_ - mu_p)/T
        xm = (Ep_ + mu_p)/T

        fp = _fp_vec(xp, l, lbar)
        fm = _fm_vec(xm, l, lbar)

        Lp = _log_zp_vec(xp, l, lbar)
        Lm = _log_zp_vec(xm, lbar, l)

        return p**2 * (
            Lp + Lm + 3*xp*fp + 3*xm*fm
        )

    panels = _add_breakpoint(_PANELS_THERMAL, _pf(T, mu - w, o, w), T)
    s_th = (Nf/pi**2) * _gl_panels(integrand, panels)

    return s_PL + s_th



##########################################################################
##########################################################################
##########################################################################
##########################################################################

def solve_point(T, mu, aS=5, aV=5, aD=5, gv=1e-4, gd=1.0,
                T0=270.0, warm_start=None, polyakov=True):
    """Gap solution + fugacities at (T, mu). Returns dict of calculator args.

    Finds the absolute minimum of the thermodynamic potential by solving from
    multiple initial guesses and selecting the converged solution with the
    lowest potential value.

    Forces NJL when T < _T_PNJL_MIN because a1/b1 diverge as T->0.
    Sets module-level globals explicitly so constraint functions always see
    the correct parameters for this call.
    """
    global Lamba_CutOff, Gs, m0, Gv, Gd

    state = str(int(round(float(aS))))
    if state not in variable_map:
        raise ValueError(
            f"Invalid aS={aS}. Available states: "
            f"{sorted(variable_map.keys())}"
        )

    Lamba_CutOff, Gs, m0 = variable_map[state]
    Gv = gv * Gs
    Gd = gd * Gs

    use_polyakov = polyakov and (T >= _T_PNJL_MIN)

    if use_polyakov:
        x = np.asarray(
            Pot_Sol(T, mu, T0, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )
    else:
        x = np.asarray(
            Pot_Sol_NJL(T, mu, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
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


# Maximum mu step as a fraction of T for continuation walks.
# Smaller = more steps but safer convergence across phase transitions.
MAX_MU_STEP = 20.0   # MeV; absolute cap independent of T


def solve_point_continuation(T, mu, aS=5, aV=5, aD=5, gv=1e-4, gd=1.0, T0=270.0,
                              warm_start=None, warm_mu=0.0, polyakov=True):
    """Solve at ``mu`` using short chemical-potential steps to track the
    absolute minimum across possible first-order transitions.

    Strategy: walk in steps of at most MAX_MU_STEP MeV from warm_mu to mu,
    using the previous solution as warm start. At each step, Pot_Sol_NJL/
    Pot_Sol already try multiple guesses and pick the lowest potential, so
    the walk reliably follows the global minimum.

    If warm_start is None, anchor at mu=0 with a cold start first.
    """
    if warm_start is None:
        anchor_pt, anchor_state = solve_point(T, 0.0, aS, aV, aD, gv=gv,
                                              gd=gd, T0=T0, warm_start=None,
                                              polyakov=polyakov)
        if mu == 0.0:
            return anchor_pt, anchor_state
        state_out = anchor_state
        start_mu = 0.0
    else:
        state_out = warm_start
        start_mu = float(warm_mu)

    if mu == start_mu:
        point, state_out = solve_point(T, mu, aS, aV, aD, gv=gv, gd=gd,
                                       T0=T0, warm_start=state_out,
                                       polyakov=polyakov)
        return point, state_out

    distance = abs(mu - start_mu)
    n_steps = max(1, int(np.ceil(distance / MAX_MU_STEP)))
    point = None
    for step_mu in np.linspace(start_mu, mu, n_steps + 1)[1:]:
        point, state_out = solve_point(
            T, step_mu, aS, aV, aD, gv=gv, gd=gd, T0=T0,
            warm_start=state_out, polyakov=polyakov,
        )
    return point, state_out







def plot_potential_at_jump(jump, T, mu_before, mu_after, nsigma=500):

    sigma_1, omega_1 = jump["sigma"], jump["omega"]
    sigma_2, omega_2 = jump["sigma_after"], jump["omega_after"]

    # Linear interpolation in (sigma, omega)
    t = np.linspace(-0.2, 1.2, nsigma)

    sigma = sigma_1 + t * (sigma_2 - sigma_1)
    omega = omega_1 + t * (omega_2 - omega_1)

    def eval_potential(mu):
        V = np.array([
            Potential_NJL([s, w], T, mu)
            for s, w in zip(sigma, omega)
        ])
        return V - np.nanmin(V)

    V_before = eval_potential(mu_before)
    V_after = eval_potential(mu_after)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, V, mu, label in [
        (axes[0], V_before, mu_before, "Before"),
        (axes[1], V_after, mu_after, "After")
    ]:

        ax.plot(t, V, color="steelblue", lw=2)

        ax.scatter([0, 1], [V[0], V[-1]],
                   c=["forestgreen", "firebrick"], s=70, zorder=5)

        ax.set_xlabel(r"Interpolation parameter $t$")
        ax.set_ylabel(r"$\Omega-\Omega_{\min}$")
        ax.set_title(rf"{label}: $\mu={mu:.2f}$ MeV")
        ax.grid(alpha=0.3)

    axes[0].set_xticks([0, 1], ["Initial", "Final"])
    axes[1].set_xticks([0, 1], ["Initial", "Final"])

    fig.suptitle(
        rf"Potential along $(\sigma,\omega)$ interpolation | "
        rf"$T={T:.2f}$ MeV"
    )

    plt.tight_layout()
    plt.show()



# =============================================================
# CSV UTILITIES
# =============================================================

def load_csv(path):
    """Load CSV into a dictionary keyed by (T, mu)."""
    data = {}
    if not os.path.exists(path):
        return data

    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            try:
                key = (round(float(row["T"]), 8),
                       round(float(row["mu"]), 8))
                data[key] = row
            except (ValueError, KeyError, TypeError):
                continue
    return data


def save_csv(path, row, columns):
    """Append a row, creating the CSV and header if necessary."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})




# =============================================================
# GAP EQUATION MANAGEMENT
# =============================================================

GAP_COLUMNS = ["T", "mu", "sigma", "omega", "l", "lbar"]


def get_gap_csv_path(state, gv, model):
    """Return the appropriate gap-equation CSV path."""
    directory = os.path.join(HERE, "Mean-Field Gap Equations", model)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(
        directory, f"GapEquations_state{state}_Gv{gv:g}.csv"
    )


def get_gap_cache(state, gv, model):
    """Load existing gap solutions or initialize an empty cache."""
    path = get_gap_csv_path(state, gv, model)
    cache = load_csv(path)

    print(f"\nGAP EQUATION CACHE")
    print(f"File       : {path}")
    print(f"Exists     : {os.path.exists(path)}")
    print(f"Data points: {len(cache)}")

    return path, cache


# def get_gap_solution(T, mu, gv, gd, aS, aV, aD, polyakov,
#                      cache, path, warm=None, T0 = 270):
#     """
#     Retrieve an existing gap solution or solve and save a new one.

#     Returns:
#         point, warm, status
#     """
#     global Lamba_CutOff, Gs, m0, Gv, Gd

#     key = (round(T, 8), round(mu, 8))

#     if key in cache:
#         row = cache[key]

#         # Set the same globals that solve_point sets
#         state = str(int(round(float(aS))))
#         if state not in variable_map:
#             raise ValueError(
#                 f"Invalid aS={aS}. Available states: "
#                 f"{sorted(variable_map.keys())}"
#             )

#         Lamba_CutOff, Gs, m0 = variable_map[state]
#         Gv = gv * Gs
#         Gd = gd * Gs

#         l = float(row["l"]) if polyakov else 1.0
#         lbar = float(row["lbar"]) if polyakov else 1.0

#         # Same keys as the dictionary returned by solve_point
#         point = dict(
#             sigma=float(row["sigma"]),
#             omega=float(row["omega"]),
#             l=l,
#             lbar=lbar,
#             fugacities=[complex(v) for v in roots(l, lbar)],
#             Lambda=Lamba_CutOff,
#             Gs=Gs,
#             m0=m0,
#             T=T,
#             mu=mu,
#             Gd=Gd,
#             a_S=aS,
#             a_V=aV,
#             a_D=aD,
#         )

#         status = "OLD"

#     else:
#         point, _ = solve_point(
#             T=T, mu=mu,
#             aS=aS, aV=aV, aD=aD,
#             gv=gv, gd=gd,
#             T0=T0,
#             warm_start=warm,
#             polyakov=polyakov
#         )

#         row = {
#             "T": T,
#             "mu": mu,
#             "sigma": point["sigma"],
#             "omega": point["omega"],
#             "l": point["l"] if polyakov else 1.0,
#             "lbar": point["lbar"] if polyakov else 1.0
#         }

#         save_csv(path, row, GAP_COLUMNS)
#         cache[key] = {k: str(v) for k, v in row.items()}

#         status = "NEW"
#         print("New gap solution SAVED.", flush=True)

#     warm = np.array([
#         point["l"], point["lbar"],
#         point["sigma"], point["omega"]
#     ], dtype=float)

#     return point, warm, status

def _set_form_factor_states(a1, a2, a3):
    """Set the module-level states read by G(p) and the constraints."""
    global aS, aV, aD
    aS, aV, aD = a1, a2, a3


def get_gap_solution(T, mu, gv, gd, aS, aV, aD, polyakov,
                     cache, path, warm=None, T0 = 270):
    """
    Retrieve an existing gap solution or solve and save a new one.

    Returns:
        point, warm, status
    """
    global Lamba_CutOff, Gs, m0, Gv, Gd

    _set_form_factor_states(aS, aV, aD)

    key = (round(T, 8), round(mu, 8))

    if key in cache:
        row = cache[key]

        # Set the same globals that solve_point sets
        state = str(int(round(float(aS))))
        if state not in variable_map:
            raise ValueError(
                f"Invalid aS={aS}. Available states: "
                f"{sorted(variable_map.keys())}"
            )

        Lamba_CutOff, Gs, m0 = variable_map[state]
        Gv = gv * Gs
        Gd = gd * Gs

        l = float(row["l"]) if polyakov else 1.0
        lbar = float(row["lbar"]) if polyakov else 1.0

        # Same keys as the dictionary returned by solve_point
        point = dict(
            sigma=float(row["sigma"]),
            omega=float(row["omega"]),
            l=l,
            lbar=lbar,
            fugacities=[complex(v) for v in roots(l, lbar)],
            Lambda=Lamba_CutOff,
            Gs=Gs,
            m0=m0,
            T=T,
            mu=mu,
            Gd=Gd,
            a_S=aS,
            a_V=aV,
            a_D=aD,
        )

        status = "OLD"

    else:
        point, _ = solve_point(
            T=T, mu=mu,
            aS=aS, aV=aV, aD=aD,
            gv=gv, gd=gd,
            T0=T0,
            warm_start=warm,
            polyakov=polyakov
        )

        row = {
            "T": T,
            "mu": mu,
            "sigma": point["sigma"],
            "omega": point["omega"],
            "l": point["l"] if polyakov else 1.0,
            "lbar": point["lbar"] if polyakov else 1.0
        }

        save_csv(path, row, GAP_COLUMNS)
        cache[key] = {k: str(v) for k, v in row.items()}

        status = "NEW"
        # print("New gap solution SAVED.", flush=True)

    warm = np.array([
        point["l"], point["lbar"],
        point["sigma"], point["omega"]
    ], dtype=float)

    return point, warm, status


# Drop-in replacement for main() in nonlocal_phaseshift.py.
# Replace the existing `def main():` (down to, not including,
# `if __name__ == "__main__":`) with this function.
#
# CSV handling now goes through get_gap_cache() and get_gap_solution().

# Drop-in replacement for main() in nonlocal_phaseshift.py.
# Replace the existing `def main():` (down to, not including,
# `if __name__ == "__main__":`) with this function.
#
# CSV handling now goes through get_gap_cache() and get_gap_solution().
# Every temperature used in main() is rounded to --accuracy decimals
# (make_T_grid for the T grids, round() for --Tfix).


def make_T_grid(Tmin, Tmax, nT, accuracy=0):
    if accuracy not in (0, 1, 2):
        raise ValueError("Accuracy must be 0, 1, or 2.")

    grid = np.linspace(Tmin, Tmax, nT)
    return np.round(grid, decimals=accuracy)


def main():
    global Lamba_CutOff, Gs, m0, Gv, Gd, aS, aV, aD

    start = time.perf_counter()

    # =====================================================
    # ARGUMENTS
    # =====================================================

    class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
        """Keep description/epilog layout; append defaults (except None/False)."""
        def _get_help_string(self, action):
            h = action.help or ""
            d = action.default
            if ("%(default)" not in h and d is not None and d is not False
                    and d is not argparse.SUPPRESS):
                h += " (default: %(default)s)"
            return h

    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        description="""\
Non-local NJL/PNJL gap equations along one line of the (T, mu) plane.

Solves for (sigma, omega) [NJL] or (l, lbar, sigma, omega) [PNJL] at each grid
point (global minimum of the potential over several initial guesses, warm-
started from the previous point). T and mu are in MeV; sigma, omega in MeV.

Cache (read and appended, one row per (T, mu)):
  Mean-Field Gap Equations/<model>/GapEquations_state<state>_Gv<gv>.csv
  columns T, mu, sigma, omega, l, lbar  (l = lbar = 1 for NJL).
Points already in the cache are not re-solved. The file name depends only on
model, state and Gv/Gs (not on Gd/Gs, T0 or the grid).

Afterwards the fields are plotted vs the scan variable; for every jump in
sigma larger than --sigma_jump a second figure shows the (NJL) potential
along the straight (sigma, omega) path between the two solutions. Nothing
but the CSV is written to disk.""",
        epilog="""\
examples:
  python MeanField_Potential.py --Hot --model PNJL --state 5 --Tmin 10 --Tmax 300 --nT 291
  python MeanField_Potential.py --Cold --model NJL --mumin 0 --mumax 600 --nmu 601
  python MeanField_Potential.py --Tscan --mufix 300 --Tmin 1 --Tmax 200 --nT 200
  python MeanField_Potential.py ---muscan --Tfix 50 --mumax 600 --nmu 301 --gv 0.5""",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--Hot", action="store_true",
                      help="T scan at mu = 0 over --Tmin..--Tmax (--nT points, "
                           "rounded to --accuracy decimals)")
    mode.add_argument("--Cold", action="store_true",
                      help="mu scan at T = 1 MeV (cold proxy for T = 0) over "
                           "--mumin..--mumax (--nmu points); --Tfix is ignored")
    mode.add_argument("--Tscan", action="store_true",
                      help="T scan at fixed mu = --mufix over --Tmin..--Tmax")
    mode.add_argument("---muscan", action="store_true",
                      help="mu scan at fixed T = --Tfix over --mumin..--mumax. "
                           "NOTE: spelled with THREE dashes; '--muscan' is "
                           "rejected")

    phys = parser.add_argument_group("model and couplings")
    phys.add_argument("--model", choices=["NJL", "PNJL"], default="PNJL",
                      help="NJL, or PNJL with Polyakov loop (PNJL falls back "
                           "to NJL below T = 1 MeV)")
    phys.add_argument("--state", choices=list(variable_map.keys()), default="5",
                      help="parameter set (Lambda, Gs, m0) from variable_map; "
                           "also selects the form factor of all channels: "
                           "2/3/4/5 = Lorentzian 1/(1+(p/Lambda)^2n) with "
                           "n = 10/5/3/2, 6 = Gaussian exp(-p^2/Lambda^2); "
                           "0 = form factor 1 (no momentum cutoff in the "
                           "code, integrals run to 20 GeV)")
    phys.add_argument("--T0", type=float, default=270, metavar="MeV",
                      help="Polyakov-loop potential parameter T0 (PNJL only; "
                           "not part of the cache file name)")
    phys.add_argument("--gv", type=float, default=1.0, metavar="GV/GS",
                      help="vector coupling ratio Gv/Gs (enters the cache "
                           "file name as Gv<gv:g>)")
    phys.add_argument("--gd", type=float, default=1.0, metavar="GD/GS",
                      help="diquark coupling ratio Gd/Gs; does not enter the "
                           "mean-field gap equations (only printed / passed "
                           "on in the returned point)")

    tgrid = parser.add_argument_group("temperature grid (MeV)")
    tgrid.add_argument("--Tmin", type=float, default=10,
                       help="first temperature, > 0 (--Hot/--Tscan)")
    tgrid.add_argument("--Tmax", type=float, default=500,
                       help="last temperature, > Tmin (--Hot/--Tscan)")
    tgrid.add_argument("--nT", type=int, default=100,
                       help="number of temperatures, >= 2 (linspace; "
                            "--Hot/--Tscan)")
    tgrid.add_argument("--Tfix", type=float, default=1,
                       help="fixed temperature for ---muscan (rounded to "
                            "--accuracy decimals, must stay > 0)")
    tgrid.add_argument("--accuracy", type=int, choices=[0, 1, 2], default=0,
                       help="decimals kept in every temperature value (the T "
                            "grid of --Hot/--Tscan and --Tfix); 0 = integer MeV")

    mgrid = parser.add_argument_group("chemical-potential grid (MeV)")
    mgrid.add_argument("--mumin", type=float, default=0,
                       help="first quark chemical potential, >= 0 "
                            "(--Cold/---muscan)")
    mgrid.add_argument("--mumax", type=float, default=500,
                       help="last chemical potential, > mumin "
                            "(--Cold/---muscan)")
    mgrid.add_argument("--nmu", type=int, default=100,
                       help="number of mu values, >= 2 (linspace, not "
                            "rounded; --Cold/---muscan)")
    mgrid.add_argument("--mufix", type=float, default=0,
                       help="fixed chemical potential for --Tscan")

    jumps = parser.add_argument_group("jump diagnostics")
    jumps.add_argument("--sigma_jump", type=float, default=20.0, metavar="MeV",
                       help="|delta sigma| between consecutive grid points "
                            "above which a jump is flagged, marked in the plot "
                            "and analysed")
    jumps.add_argument("--nsigma", type=int, default=500, metavar="N",
                       help="points on the (sigma, omega) interpolation path "
                            "(t in [-0.2, 1.2]) of each jump's potential plot")

    args = parser.parse_args()

    # =====================================================
    # SCAN CONFIGURATION
    # =====================================================

    if args.Hot:

        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Require nT >= 2 and 0 < Tmin < Tmax.")

        grid = make_T_grid(args.Tmin, args.Tmax, args.nT, args.accuracy)
        xlabel = r"$T$ [MeV]"
        title_coordinate = r"$\mu=0$ MeV"
        model = args.model

    elif args.Cold:

        if args.nmu < 2 or args.mumin < 0 or args.mumax <= args.mumin:
            parser.error("Require nmu >= 2 and 0 <= mumin < mumax.")

        grid = np.linspace(args.mumin, args.mumax, args.nmu)
        xlabel = r"$\mu$ [MeV]"
        title_coordinate = r"$T=1$ MeV"
        model = args.model

    elif args.Tscan:

        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Require nT >= 2 and 0 < Tmin < Tmax.")

        grid = make_T_grid(args.Tmin, args.Tmax, args.nT, args.accuracy)
        xlabel = r"$T$ [MeV]"
        title_coordinate = rf"$\mu={args.mufix}$ MeV"
        model = args.model

    else:

        if args.nmu < 2 or args.mumin < 0 or args.mumax <= args.mumin:
            parser.error("Require nmu >= 2 and 0 <= mumin < mumax.")

        Tfix = round(args.Tfix, args.accuracy)

        if Tfix <= 0:
            parser.error(
                "Tfix must be positive after rounding to --accuracy decimals."
            )

        grid = np.linspace(args.mumin, args.mumax, args.nmu)
        xlabel = r"$\mu$ [MeV]"
        title_coordinate = rf"$T={Tfix}$ MeV"
        model = args.model

    polyakov = model == "PNJL"

    # =====================================================
    # MODEL PARAMETERS
    # =====================================================

    aS = int(args.state)
    aV = aD = aS

    Lamba_CutOff, Gs, m0 = variable_map[str(aS)]

    Gv = args.gv * Gs
    Gd = args.gd * Gs

    # =====================================================
    # INFORMATION
    # =====================================================

    print("=" * 55)
    print(f"Scan       : {'Hot' if args.Hot else 'Cold' if args.Cold else 'Tscan' if args.Tscan else 'muscan'}")
    print(f"Model      : {model}")
    print(f"Polyakov   : {polyakov}")
    print(f"State      : {aS}")
    print(f"Lambda     : {Lamba_CutOff:.3f} MeV")
    print(f"Gs         : {Gs:.8e} MeV^-2")
    print(f"m0         : {m0:.3f} MeV")
    print(f"Gv/Gs      : {args.gv}")
    print(f"Gd/Gs      : {args.gd}")
    print(f"Points     : {len(grid)}")
    print("=" * 55)

    # =====================================================
    # GAP EQUATION CACHE (path + existing solutions)
    # File name depends only on model, state and Gv/Gs.
    # =====================================================

    csv_path, cache = get_gap_cache(aS, args.gv, model)

    # =====================================================
    # SCAN
    # =====================================================

    results = {
        k: [] for k in ["l", "lbar", "sigma", "omega"]
    }

    warm = None
    previous_sigma = None
    previous_T = None
    previous_mu = None
    previous_point = None

    jump_points = []

    successful = 0
    skipped = 0
    failed = 0

    for i, value in enumerate(grid):

        # -------------------------------------------------
        # SET T AND MU
        # -------------------------------------------------

        if args.Hot:
            T, mu = float(value), 0.0

        elif args.Cold:
            T, mu = 1.0, float(value)

        elif args.Tscan:
            T, mu = float(value), args.mufix

        else:
            T, mu = Tfix, float(value)

        # -------------------------------------------------
        # LOAD FROM CACHE, OR SOLVE AND SAVE
        # -------------------------------------------------

        try:

            point, warm, status = get_gap_solution(
                T, mu,
                args.gv, args.gd,
                aS, aV, aD,
                polyakov,
                cache, csv_path,
                warm=warm,
                T0=args.T0
            )

        except (RuntimeError, ValueError) as e:

            print(
                f"WARNING [{i+1}/{len(grid)}]: {e}",
                flush=True
            )

            failed += 1

            for k in results:
                results[k].append(np.nan)

            warm = None
            previous_sigma = None
            previous_T = None
            previous_mu = None
            previous_point = None

            continue

        if status == "NEW":
            successful += 1
        else:
            skipped += 1

        # -------------------------------------------------
        # SIGMA JUMP DETECTION
        # -------------------------------------------------

        current_sigma = point["sigma"]

        if previous_sigma is not None:

            delta_sigma = abs(current_sigma - previous_sigma)

            if delta_sigma > args.sigma_jump:

                print(
                    f"\nSIGMA JUMP: {previous_sigma:.3f} -> "
                    f"{current_sigma:.3f} MeV | "
                    f"T={T:.2f}, mu={mu:.2f}"
                )

                jump_points.append({
                    "T": previous_T,
                    "mu_before": previous_mu,
                    "mu_after": mu,
                    "sigma": previous_sigma,
                    "sigma_after": current_sigma,
                    "omega": previous_point["omega"],
                    "omega_after": point["omega"],
                    "l": previous_point.get("l", np.nan),
                    "lbar": previous_point.get("lbar", np.nan),
                    "delta_sigma": delta_sigma
                })

        previous_sigma = current_sigma
        previous_T = T
        previous_mu = mu
        previous_point = dict(point)

        # -------------------------------------------------
        # STORE IN MEMORY
        # -------------------------------------------------

        for k in results:
            results[k].append(point.get(k, np.nan))

        # -------------------------------------------------
        # STATUS
        # -------------------------------------------------

        print(
            f"[{i+1}/{len(grid)}] "
            f"T={T:.2f}, mu={mu:.2f} | "
            f"sigma={point['sigma']:.3f}, "
            f"omega={point['omega']:.3f} | "
            f"{'SAVED' if status == 'NEW' else 'ALREADY SAVED'}",
            flush=True
        )

    # =====================================================
    # PLOT
    # =====================================================

    if polyakov:

        fig, axes = plt.subplots(
            2, 2,
            figsize=(11, 8),
            sharex=True
        )

        axes = axes.flatten()

        fields = [
            ("l", r"$l$", "royalblue"),
            ("lbar", r"$\bar{l}$", "darkorange"),
            ("sigma", r"$\sigma$ [MeV]", "forestgreen"),
            ("omega", r"$\omega$ [MeV]", "firebrick")
        ]

    else:

        fig, axes = plt.subplots(
            2, 1,
            figsize=(9, 7),
            sharex=True
        )

        fields = [
            ("sigma", r"$\sigma$ [MeV]", "forestgreen"),
            ("omega", r"$\omega$ [MeV]", "firebrick")
        ]

    for ax, (key, label, color) in zip(axes, fields):

        ax.plot(
            grid,
            results[key],
            color=color,
            linewidth=2
        )

        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(xlabel)

    fig.suptitle(
        f"{model} Gap Equations | aS={aS} | "
        f"{title_coordinate} | "
        rf"$G_V/G_s={args.gv}$ | $G_D/G_s={args.gd}$"
    )

    # -----------------------------------------------------
    # MARK JUMPS
    # -----------------------------------------------------

    for jump in jump_points:

        coordinate = (
            jump["T"]
            if args.Hot or args.Tscan
            else jump["mu_before"]
        )

        for ax, (key, _, _) in zip(axes, fields):

            if key in ("sigma", "omega"):

                ax.axvline(
                    coordinate,
                    color="black",
                    linestyle=":",
                    alpha=0.6
                )

    plt.tight_layout()
    plt.show()

    # =====================================================
    # POTENTIAL PLOTS
    # =====================================================

    for j, jump in enumerate(jump_points):

        print(
            f"\nAnalyzing jump {j+1}: "
            f"T={jump['T']:.2f}, "
            f"mu={jump['mu_before']:.2f}->{jump['mu_after']:.2f}"
        )

        plot_potential_at_jump(
            jump,
            T=jump["T"],
            mu_before=jump["mu_before"],
            mu_after=jump["mu_after"],
            nsigma=args.nsigma
        )

    if not jump_points:
        print("\nNo large sigma jumps detected.")

    # =====================================================
    # FINAL
    # =====================================================

    print("\n" + "=" * 55)
    print("SCAN COMPLETED")
    print(f"Successful new points: {successful}")
    print(f"Already saved points : {skipped}")
    print(f"Failed points        : {failed}")
    print(f"CSV                  : {csv_path}")
    print(f"Elapsed time         : {(time.perf_counter()-start)/60:.2f} min")
    print("=" * 55)
    
if __name__ == "__main__":
    main()
