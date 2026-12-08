

#!/usr/bin/env python
"""Non-local NJL diquark mean-field solver.

Structure follows the first non-local PNJL/NJL script:
  1. Parameter sets from variable_map
  2. Non-local G(p), V(p), D(p) form factors
  3. NJL diquark gap equations for (sigma, omega, Delta)
  4. Multiple fsolve starting points
  5. Compare converged solutions using the thermodynamic potential
  6. Scan in chemical potential and plot sigma, omega and Delta

Example:
    python scripts/MF_Diquarks.py --state 5 --T 20 --mumin 0 --mumax 600 --mustep 10
"""

import argparse
import os
import sys
import time
from math import sqrt, pi
import numpy as np
import scipy.integrate
from scipy.optimize import fsolve
from scipy.special import expit
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))

# ============================================================================
# Parameter sets -- SAME STRUCTURE AS FIRST CODE
# ============================================================================
variable_map = {
    "0": (631,  5.074e-6,  5.5),
    "2": (649.2,  2.36    / (649.2)**2,  4.71),
    "3": (666.5,  2.49    / (666.5)**2,  4.09),
    "4": (685.8,  2.59    / (685.8)**2,  3.25),
    "5": (703.442, 2.57512 / (703.442)**2, 2.36668),
    "6": (891.044, 3.88079 / (891.044)**2, 2.18),
}

Nc = 3.0
Nf = 2.0

ND_Integral_Bound = 20000.0
SOLVER_TOL = 1e-7

Lamba_CutOff = None
Gs = None
Gv = None
Gd = None
m0 = None
DivergentCutOff = None
aS = None
aV = None
aD = None

# ============================================================================
# Non-local form factors -- SAME FORM AS FIRST CODE
# ============================================================================
def form_factor(a, x, Lambda):
    """Non-local form factor corresponding to Form2Factor in the first code."""
    x = np.asarray(x, dtype=float)
    if a == 0:
        return np.ones_like(x)
    if a == 1:
        return (x <= Lambda).astype(float)
    exponent = {2: 20, 3: 10, 4: 6, 5: 4, 6: None}[int(a)]
    if exponent is None:
        return np.exp(-np.log(2.0) * x*x / (Lambda*Lambda))
    return 1.0 / (1.0 + (x/Lambda)**exponent)

def G(p):
    return form_factor(aS, p, Lamba_CutOff)

def V(p):
    return form_factor(aV, p, Lamba_CutOff)

def D(p):
    return form_factor(aD, p, Lamba_CutOff)

def _G_vec(p):
    return form_factor(aS, p, Lamba_CutOff)

def _V_vec(p):
    return form_factor(aV, p, Lamba_CutOff)

def _D_vec(p):
    return form_factor(aD, p, Lamba_CutOff)

def M(p, o):
    return m0 + o*G(p)

def Mu(p, mu, w):
    return mu - w*V(p)

def Ep(p, o):
    return sqrt(p*p + M(p, o)**2)

# ============================================================================
# Quasiparticle energies -- EXACT CONVENTION FROM ORIGINAL CODE
#
# epsilonpm(p,mu,o,w,s) = Ep + s*Mu
#
# s=+1: Ep + Mu
# s=-1: Ep - Mu
# ============================================================================
def epsilonpm(p, mu, o, w, s):
    return Ep(p, o) + s*Mu(p, mu, w)

def Epm(p, mu, o, w, Delta, s):
    eps = epsilonpm(p, mu, o, w, s)
    return np.sqrt(eps*eps + (Delta*D(p))**2 + 1e-12)

# ============================================================================
# Stable Fermi function
# ============================================================================
def n(E, T):
    if T <= 0:
        return np.heaviside(-np.asarray(E), 0.5)
    return expit(-np.asarray(E)/T)

def _fermi_vec(E, T):
    if T <= 0:
        return np.heaviside(-E, 0.5)
    return expit(-E/T)

# ============================================================================
# Gauss-Legendre quadrature
# ============================================================================
_GL_N = 256
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)

_PANELS = np.array([
    0.0, 30.0, 80.0, 150.0, 300.0, 500.0, 700.0,
    1000.0, 1500.0, 2500.0, 5000.0, 10000.0, 20000.0
])

def _integration_panels():
    if aS == 0:
        cutoff = float(DivergentCutOff)

        if cutoff <= 0.0:
            raise ValueError(
                "DivergentCutOff must be positive for aS == 0"
            )

        panels = _PANELS[_PANELS < cutoff]

        if len(panels) == 0 or panels[-1] != cutoff:
            panels = np.append(panels, cutoff)

        return np.unique(panels)

    return _PANELS.copy()


def _gl_panels(func_vec, panels):
    total = 0.0
    for aa, bb in zip(panels[:-1], panels[1:]):
        if bb <= aa:
            continue
        mid = 0.5*(aa + bb)
        half = 0.5*(bb - aa)
        pts = mid + half*_gl_x
        values = np.asarray(func_vec(pts), dtype=float)
        total += half*np.dot(_gl_w, values)
    return total

def _add_breakpoint(panels, pf):
    if pf is None or not np.isfinite(pf):
        return panels
    if pf <= 0.0 or pf >= panels[-1]:
        return panels
    extra = np.array([
        max(0.0, pf - 20.0),
        pf,
        pf + 20.0
    ])
    return np.unique(np.concatenate([panels, extra]))

def _pf(mu_eff, o):
    """Physical Fermi-momentum estimate used only to align GL panels."""
    mass = abs(float(M(0.0, o)))
    value = mu_eff*mu_eff - mass*mass
    if value > 0.0:
        return sqrt(value)
    return None

# ============================================================================
# NJL DIQUARK THERMODYNAMIC POTENTIAL
# ============================================================================
def Potential_NJL_Diquark(x, T, mu):
    o, w, Delta = map(float, x)

    C = o*o/(4.0*Gs)
    C -= w*w/(4.0*Gv)
    C += Delta*Delta/(4.0*Gd)

    mesh = _integration_panels()

    # Paired vacuum contribution
    def paired_vac(p):
        Gp = _G_vec(p)
        Dp = _D_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        E0 = np.sqrt(p*p + m0*m0)
        mu_p = mu - w*_V_vec(p)

        eps_plus = Ep_ + mu_p
        eps_minus = Ep_ - mu_p

        Eplus = np.sqrt(eps_plus*eps_plus + (Delta*Dp)**2 + 1e-12)
        Eminus = np.sqrt(eps_minus*eps_minus + (Delta*Dp)**2 + 1e-12)

        return p*p*(Eplus + Eminus - 2.0*E0)

    # Unpaired vacuum contribution
    def unpaired_vac(p):
        Gp = _G_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        E0 = np.sqrt(p*p + m0*m0)
        return p*p*(Ep_ - E0)

    # Thermal paired contribution
    def thermal_pair_plus(p):
        Gp = _G_vec(p)
        Dp = _D_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*_V_vec(p)
        eps = Ep_ + mu_p
        E = np.sqrt(eps*eps + (Delta*Dp)**2 + 1e-12)
        return p*p*2.0*T*np.logaddexp(0.0, -E/T)

    def thermal_pair_minus(p):
        Gp = _G_vec(p)
        Dp = _D_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*_V_vec(p)
        eps = Ep_ - mu_p
        E = np.sqrt(eps*eps + (Delta*Dp)**2 + 1e-12)
        return p*p*2.0*T*np.logaddexp(0.0, -E/T)

    # Unpaired thermal contributions -- same epsilon convention
    def thermal_unpaired_plus(p):
        Gp = _G_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*_V_vec(p)
        eps = Ep_ + mu_p
        return p*p*T*np.logaddexp(0.0, -eps/T)

    def thermal_unpaired_minus(p):
        Gp = _G_vec(p)
        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*_V_vec(p)
        eps = Ep_ - mu_p
        return p*p*T*np.logaddexp(0.0, -eps/T)

    Q = 0.0
    Q += _gl_panels(paired_vac, mesh)
    Q += _gl_panels(unpaired_vac, mesh)
    Q += _gl_panels(thermal_pair_plus, mesh)
    Q += _gl_panels(thermal_pair_minus, mesh)
    Q += _gl_panels(thermal_unpaired_plus, mesh)
    Q += _gl_panels(thermal_unpaired_minus, mesh)

    return C - 2.0*Nf*(4.0*pi/(2.0*pi)**3)*Q





# ============================================================================
# MASS GAP EQUATION
#
# Direct translation of the original m_constraint().
# ============================================================================
def m_constraint_NJL_Diquark(x, T, mu):
    o, w, Delta = map(float, x)

    mu_eff = mu - w
    pf = _pf(mu_eff, o)
    panels = _add_breakpoint(_integration_panels(), pf)

    def integrand(p):
        Gp = _G_vec(p)
        Dp = _D_vec(p)
        Vp = _V_vec(p)

        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*Vp

        eps_plus = Ep_ + mu_p
        eps_minus = Ep_ - mu_p

        Eplus = np.sqrt(
            eps_plus*eps_plus + (Delta*Dp)**2 + 1e-12
        )
        Eminus = np.sqrt(
            eps_minus*eps_minus + (Delta*Dp)**2 + 1e-12
        )

        fplus = _fermi_vec(Eplus, T)
        fminus = _fermi_vec(Eminus, T)

        return p*p*(Gp*Mp/Ep_)*(
            eps_plus/Eplus*(1.0 - 2.0*fplus)
            + eps_minus/Eminus*(1.0 - 2.0*fminus)
            + _fermi_vec(-eps_plus, T)
            - _fermi_vec(eps_minus, T)
        )

    C = _gl_panels(integrand, panels)

    return (
        o
        - 4.0*Nf*Gs*(4.0*pi/(2.0*pi)**3)*C
    )

# ============================================================================
# VECTOR GAP EQUATION
#
# IMPORTANT:
# This preserves the signs from your ORIGINAL code:
#
# + epsilon_plus/Eplus (1-2n(Eplus))
# - epsilon_minus/Eminus (1-2n(Eminus))
# - n(epsilon_plus)
# + n(epsilon_minus)
#
# Therefore positive mu gives positive omega.
# ============================================================================
def mu_star_constraint_NJL_Diquark(x, T, mu):
    o, w, Delta = map(float, x)

    mu_eff = mu - w
    pf = _pf(mu_eff, o)
    panels = _add_breakpoint(_integration_panels(), pf)

    def integrand(p):
        Vp = _V_vec(p)
        Gp = _G_vec(p)
        Dp = _D_vec(p)

        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*Vp

        eps_plus = Ep_ + mu_p
        eps_minus = Ep_ - mu_p

        Eplus = np.sqrt(
            eps_plus*eps_plus + (Delta*Dp)**2 + 1e-12
        )
        Eminus = np.sqrt(
            eps_minus*eps_minus + (Delta*Dp)**2 + 1e-12
        )

        fplus = _fermi_vec(Eplus, T)
        fminus = _fermi_vec(Eminus, T)

        return p*p*Vp*(
            eps_plus/Eplus*(1.0 - 2.0*fplus)
            - eps_minus/Eminus*(1.0 - 2.0*fminus)
            - _fermi_vec(eps_plus, T)
            + _fermi_vec(eps_minus, T)
        )

    C = _gl_panels(integrand, panels)

    return (
        w
        - 4.0*Nf*Gv*(4.0*pi/(2.0*pi)**3)*C
    )

# ============================================================================
# DIQUARK GAP EQUATION
#
# Direct translation of the original Delta_constraint().
# ============================================================================
def Delta_constraint_NJL_Diquark(x, T, mu):
    o, w, Delta = map(float, x)

    mu_eff = mu - w
    pf = _pf(mu_eff, o)
    panels = _add_breakpoint(_integration_panels(), pf)

    def integrand(p):
        Dp = _D_vec(p)
        Gp = _G_vec(p)
        Vp = _V_vec(p)

        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)
        mu_p = mu - w*Vp

        eps_plus = Ep_ + mu_p
        eps_minus = Ep_ - mu_p

        Eplus = np.sqrt(
            eps_plus*eps_plus + (Delta*Dp)**2 + 1e-12
        )
        Eminus = np.sqrt(
            eps_minus*eps_minus + (Delta*Dp)**2 + 1e-12
        )

        fplus = _fermi_vec(Eplus, T)
        fminus = _fermi_vec(Eminus, T)

        return p*p*Dp*Dp*Delta*(
            (1.0 - 2.0*fplus)/Eplus
            +(1.0 - 2.0*fminus)/Eminus
        )

    C = _gl_panels(integrand, panels)

    return (
        Delta
        - 4.0*Nf*Gd*(4.0*pi/(2.0*pi)**3)*C
    )

# ============================================================================
# COMPLETE GAP SYSTEM
# ============================================================================
def gap_system(x, T, mu):
    return np.array([
        m_constraint_NJL_Diquark(x, T, mu),
        mu_star_constraint_NJL_Diquark(x, T, mu),
        Delta_constraint_NJL_Diquark(x, T, mu),
    ], dtype=float)

# ============================================================================
# SOLVER
# ============================================================================
def Pot_Sol_NJL(T, mu, a1=5, a2=5, a3=5, warm_start=None):
    global aS, aV, aD, DivergentCutOff

    aS, aV, aD = a1, a2, a3
    DivergentCutOff = Lamba_CutOff if aS == 0 else 20000.0

    def system(x):
        return gap_system(x, T, mu)

    def solve(guess):
        try:
            sol, info, ier, msg = fsolve(
                system,
                np.asarray(guess, dtype=float),
                xtol=1e-11,
                maxfev=50000,
                full_output=True,
            )

            if ier != 1 or not np.all(np.isfinite(sol)):
                return None

            if np.linalg.norm(system(sol)) >= SOLVER_TOL:
                return None

            sol = sol.copy()
            sol[2] = abs(sol[2])
            return sol

        except Exception:
            return None

    def get_potential(sol):
        try:
            p = Potential_NJL_Diquark(sol, T, mu)
            return p if np.isfinite(p) else np.inf
        except Exception:
            return np.inf

    def add_unique(sol, arr):
        if sol is None:
            return
        if not any(np.linalg.norm(sol - old) < 1e-4 for old in arr):
            arr.append(sol)

    # ------------------------------------------------------------
    # Warm start
    # ------------------------------------------------------------
    warm_sol = None

    if warm_start is not None:
        try:
            ws = np.asarray(warm_start, dtype=float).copy()
            ws[2] = abs(ws[2])
            warm_sol = solve(ws)

            # If previous point is superconducting, this is by far
            # the cheapest and best continuation.
            if warm_sol is not None and warm_sol[2] > 1e-5:
                return warm_sol

        except Exception:
            pass

    # ------------------------------------------------------------
    # Normal branch -- keep this essentially identical to original
    # ------------------------------------------------------------
    mu_abs = abs(float(mu))

    sigma_guesses = [
        max(10.0, m0),
        150.0,
        300.0,
    ]

    omega_guesses = [
        0.0,
        0.05 * mu_abs,
        0.15 * mu_abs,
        0.30 * mu_abs,
    ]

    normal_solutions = []

    if warm_sol is not None and warm_sol[2] <= 1e-5:
        add_unique(warm_sol, normal_solutions)

    if len(normal_solutions) == 0:
        for sig in sigma_guesses:
            for om in omega_guesses:
                sol = solve([sig, om, 0.0])
                add_unique(sol, normal_solutions)

    if len(normal_solutions) == 0:
        raise RuntimeError(
            f"NJL gap solve failed at T={T:g}, mu={mu:g}"
        )

    # Pick best normal solution
    normal_potentials = [
        get_potential(sol)
        for sol in normal_solutions
    ]

    normal = normal_solutions[
        int(np.argmin(normal_potentials))
    ]

    normal_pot = get_potential(normal)

    # ------------------------------------------------------------
    # Superconducting search
    #
    # STAGED:
    #
    # First try only the most likely Delta values.
    # If nothing is found, expand the search.
    # ------------------------------------------------------------

    sc_solutions = []

    sig0 = normal[0]
    om0 = normal[1]

    # Stage 1: cheap
    for d in [10.0, 50.0]:
        sol = solve([sig0, om0, d])

        if sol is not None and sol[2] > 1e-5:
            add_unique(sol, sc_solutions)

    # If we found a SC solution, don't search further unless
    # we need to compare another possible SC branch.
    if len(sc_solutions) == 0:

        # Stage 2: moderate
        for d in [1.0, 25.0, 100.0]:
            sol = solve([sig0, om0, d])

            if sol is not None and sol[2] > 1e-5:
                add_unique(sol, sc_solutions)

    # Stage 3: only if still nothing found
    #
    # This is the expensive part, and should only happen when
    # the first two stages failed.
    if len(sc_solutions) == 0:

        for d in [150.0, 200.0]:

            sol = solve([sig0, om0, d])

            if sol is not None and sol[2] > 1e-5:
                add_unique(sol, sc_solutions)

    # ------------------------------------------------------------
    # If no SC solution exists/found, normal solution wins.
    # ------------------------------------------------------------
    if len(sc_solutions) == 0:
        return normal

    # ------------------------------------------------------------
    # Compare thermodynamic potentials
    # ------------------------------------------------------------
    candidates = [normal] + sc_solutions

    potentials = [
        normal_pot
    ]

    potentials.extend(
        get_potential(sol)
        for sol in sc_solutions
    )

    return candidates[
        int(np.argmin(potentials))
    ]

# ============================================================================
# Scan in mu
# ============================================================================
def scan_mu(
    T,
    mu_values,
    a1=5,
    a2=5,
    a3=5,
    initial_guess=None,
):
    results = []

    warm = initial_guess

    for i, mu in enumerate(mu_values):
        print(
            f"[{i+1:4d}/{len(mu_values):4d}] "
            f"T={T:g} MeV  mu={mu:g} MeV",
            end="",
            flush=True,
        )

        t0 = time.time()

        # Try warm continuation first.
        try:
            sol = Pot_Sol_NJL(
                T,
                mu,
                a1=a1,
                a2=a2,
                a3=a3,
                warm_start=warm,
            )
        except RuntimeError:
            # Retry without warm start.
            sol = Pot_Sol_NJL(
                T,
                mu,
                a1=a1,
                a2=a2,
                a3=a3,
                warm_start=None,
            )

        results.append(sol)
        warm = sol.copy()

        print(
            f"  sigma={sol[0]:10.4f}"
            f"  omega={sol[1]:10.4f}"
            f"  Delta={sol[2]:10.4f}"
            f"  ({time.time()-t0:.2f}s)"
        )

    return np.asarray(results)



# # ============================================================================
    Thermodynamics
# # ============================================================================


def Number_Density_NJL_Diquark(x, T, mu):
    """Partial derivative dOmega/dmu at fixed (o, w, Delta, T)."""
    o, w, Delta = map(float, x)

    mesh = _integration_panels()

    def dQ_dmu(p):
        Gp = _G_vec(p)
        Dp = _D_vec(p)
        Vp = _V_vec(p)

        Mp = m0 + o*Gp
        Ep_ = np.sqrt(p*p + Mp*Mp)

        mu_p = mu - w*Vp

        eps_plus = Ep_ + mu_p
        eps_minus = Ep_ - mu_p

        Eplus = np.sqrt(
            eps_plus*eps_plus + (Delta*Dp)**2 + 1e-12
        )
        Eminus = np.sqrt(
            eps_minus*eps_minus + (Delta*Dp)**2 + 1e-12
        )

        # dE_+/dmu and dE_-/dmu
        dEplus_dmu = eps_plus / Eplus
        dEminus_dmu = -eps_minus / Eminus

        # Paired vacuum contribution
        dQ_vac = dEplus_dmu + dEminus_dmu

        # Thermal paired contribution
        nplus = _fermi_vec(Eplus, T)
        nminus = _fermi_vec(Eminus, T)

        dQ_thermal_pair = (
            -2.0*nplus*dEplus_dmu
            -2.0*nminus*dEminus_dmu
        )

        # Unpaired thermal contribution
        n_eps_plus = _fermi_vec(eps_plus, T)
        n_eps_minus = _fermi_vec(eps_minus, T)

        # d(eps_plus)/dmu = +1
        # d(eps_minus)/dmu = -1
        dQ_thermal_unpaired = (
            -n_eps_plus
            + n_eps_minus
        )

        return p*p * (
            dQ_vac
            + dQ_thermal_pair
            + dQ_thermal_unpaired
        )

    dQ = _gl_panels(dQ_dmu, mesh)

    prefactor = 2.0*Nf*(4.0*pi/(2.0*pi)**3)

    # Omega = C - prefactor * Q
    return prefactor * dQ



# ============================================================================
# Main
# ============================================================================
def main():
    global Lamba_CutOff, Gs, Gv, Gd, m0
    global aS, aV, aD, DivergentCutOff

    parser = argparse.ArgumentParser(
        description=(
            "Non-local NJL (no Polyakov loop) diquark mean field: solves the gap\n"
            "equations for (sigma, omega, Delta) along a quark-chemical-potential scan\n"
            "at fixed T. At each mu the previous solution is tried first (an SC\n"
            "solution with Delta > 1e-5 is accepted immediately); otherwise normal\n"
            "(Delta=0) and superconducting branches are searched from several\n"
            "starting points and the one with the lowest Omega is kept.\n\n"
            "Couplings are HARDCODED in main(): Gv = 0.5 Gs, Gd = 0.75 Gs (no CLI).\n"
            "Parameter sets come from THIS file's variable_map, which differs from\n"
            "nonlocal_phaseshift / MeanField_Potential (state 0 and rounding of 2,3,6).\n\n"
            "Writes ./nonlocal_NJL_diquark_state<state>_T<T>.csv (current working\n"
            "directory; columns mu,sigma,omega,Delta in MeV) and plots sigma, omega,\n"
            "Delta vs mu. Units: T, mu, sigma, omega, Delta in MeV."
        ),
        epilog=(
            "examples:\n"
            "  python MF_Diquarks.py --state 5 --T 20 --mumin 0 --mumax 600 --mustep 10\n"
            "  python MF_Diquarks.py --state 6 --aS 6 --aV 6 --aD 6 --T 10 --mumax 800\n"
            "  python MF_Diquarks.py --T 2 --mumax 1000 --save mf_diquark_T2.png\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )

    parser.add_argument(
        "--state",
        type=str,
        default="5",
        choices=sorted(variable_map.keys()),
        help="Parameter set (Lambda, Gs, m0) from MF_Diquarks.variable_map. "
             "Independent of --aS/--aV/--aD.",
    )

    parser.add_argument(
        "--T",
        type=float,
        default=20.0,
        help="Temperature in MeV (fixed for the whole scan; also used in the "
             "output file name).",
    )

    parser.add_argument(
        "--mumin",
        type=float,
        default=0.0,
        help="First quark chemical potential in MeV.",
    )

    parser.add_argument(
        "--mumax",
        type=float,
        default=3000.0,
        help="Last quark chemical potential in MeV (included; grid is "
             "arange(mumin, mumax + mustep/2, mustep)).",
    )

    parser.add_argument(
        "--mustep",
        type=float,
        default=10.0,
        help="Chemical-potential step in MeV.",
    )

    parser.add_argument(
        "--aS",
        type=int,
        default=5,
        help="Scalar form-factor index G(p): 0=contact (vacuum integral cut at Lambda), 1=sharp cutoff, 2,3,4,5=Lorentzian 1/(1+(p/Lambda)^n) with n=20,10,6,4, 6=Gaussian exp(-ln2 p^2/Lambda^2). Not tied to --state.",
    )

    parser.add_argument(
        "--aV",
        type=int,
        default=5,
        help="Vector form-factor index V(p); same convention as --aS.",
    )

    parser.add_argument(
        "--aD",
        type=int,
        default=5,
        help="Diquark form-factor index D(p); same convention as --aS.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plot window even when --save is given (without "
             "--save the window is always shown).",
    )

    parser.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="FILE",
        help="Save the sigma/omega/Delta plot to FILE (format from the "
             "extension, dpi=200). The CSV is written regardless.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load SAME parameter set as first code
    # ------------------------------------------------------------
    Lamba_CutOff, Gs, m0 = variable_map[args.state]

    # Original convention: Gv = Gs, Gd = Gs
    Gv = 0.5*Gs
    Gd = 0.75*Gs

    aS = args.aS
    aV = args.aV
    aD = args.aD
    
    DivergentCutOff = 20000.0
    
    if args.aS == 0:
        DivergentCutOff = Lamba_CutOff

    print()
    print("============================================================")
    print(" Non-local NJL diquark mean-field calculation")
    print("============================================================")
    print(f" state          = {args.state}")
    print(f" Lambda         = {Lamba_CutOff:.6f} MeV")
    print(f" Gs             = {Gs:.12e} MeV^-2")
    print(f" Gv             = {Gv:.12e} MeV^-2")
    print(f" Gd             = {Gd:.12e} MeV^-2")
    print(f" m0             = {m0:.6f} MeV")
    print(f" T              = {args.T:.6f} MeV")
    print(f" aS             = {aS}")
    print(f" aV             = {aV}")
    print(f" aD             = {aD}")
    print(f" DivergentCutOff             = {DivergentCutOff}")
    print("============================================================")
    print()

    # ------------------------------------------------------------
    # mu grid
    # ------------------------------------------------------------
    mu_values = np.arange(
        args.mumin,
        args.mumax + 0.5*args.mustep,
        args.mustep,
    )

    # ------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------
    results = scan_mu(
        args.T,
        mu_values,
        a1=aS,
        a2=aV,
        a3=aD,
    )

    sigma = results[:, 0]
    omega = results[:, 1]
    Delta = results[:, 2]

    # ------------------------------------------------------------
    # Save numerical results
    # ------------------------------------------------------------
    output_name = (
        f"nonlocal_NJL_diquark_state{args.state}"
        f"_T{args.T:g}.csv"
    )

    data = np.column_stack([
        mu_values,
        sigma,
        omega,
        Delta,
    ])

    np.savetxt(
        output_name,
        data,
        delimiter=",",
        header="mu,sigma,omega,Delta",
        comments="",
    )

    print()
    print(f"Results written to: {output_name}")

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    fig, ax = plt.subplots(
        3,
        1,
        figsize=(8, 9),
        sharex=True,
    )

    ax[0].plot(
        mu_values,
        sigma,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:blue",
    )
    ax[0].set_ylabel(r"$\sigma$ [MeV]")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(
        mu_values,
        omega,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:orange",
    )
    ax[1].axhline(
        0.0,
        color="black",
        lw=0.8,
        alpha=0.5,
    )
    ax[1].set_ylabel(r"$\omega$ [MeV]")
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(
        mu_values,
        Delta,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:red",
    )
    ax[2].axhline(
        0.0,
        color="black",
        lw=0.8,
        alpha=0.5,
    )
    ax[2].set_xlabel(r"$\mu$ [MeV]")
    ax[2].set_ylabel(r"$\Delta$ [MeV]")
    ax[2].grid(True, alpha=0.3)

    fig.suptitle(
        rf"Non-local NJL diquark: "
        rf"$T={args.T:g}$ MeV, state {args.state}"
    )

    fig.tight_layout()

    if args.save is not None:
        fig.savefig(
            args.save,
            dpi=200,
            bbox_inches="tight",
        )
        print(f"Plot written to: {args.save}")

    if args.show or args.save is None:
        plt.show()
    else:
        plt.close(fig)

if __name__ == "__main__":
    main()





# # ============================================================================
# # Main
# # ============================================================================
# def main():
#     global Lamba_CutOff, Gs, Gv, Gd, m0
#     global aS, aV, aD, DivergentCutOff

#     parser = argparse.ArgumentParser(
#         description="Non-local NJL diquark mean-field comparison"
#     )

#     parser.add_argument(
#         "--state",
#         type=str,
#         default="5",
#         choices=sorted(variable_map.keys()),
#         help="Parameter-set state from variable_map",
#     )

#     parser.add_argument(
#         "--T",
#         type=float,
#         default=1.0,
#         help="Temperature in MeV",
#     )

#     parser.add_argument(
#         "--mumin",
#         type=float,
#         default=0.0,
#         help="Minimum chemical potential in MeV",
#     )

#     parser.add_argument(
#         "--mumax",
#         type=float,
#         default=900.0,
#         help="Maximum chemical potential in MeV",
#     )

#     parser.add_argument(
#         "--mustep",
#         type=float,
#         default=10.0,
#         help="Chemical-potential step in MeV",
#     )

#     parser.add_argument(
#         "--aS",
#         type=int,
#         default=5,
#         help="Scalar non-local form-factor parameter",
#     )

#     parser.add_argument(
#         "--aV",
#         type=int,
#         default=5,
#         help="Vector non-local form-factor parameter",
#     )

#     parser.add_argument(
#         "--aD",
#         type=int,
#         default=5,
#         help="Diquark non-local form-factor parameter",
#     )

#     parser.add_argument(
#         "--show",
#         action="store_true",
#         help="Show plots interactively",
#     )

#     parser.add_argument(
#         "--save",
#         type=str,
#         default=None,
#         help="Save plots using this filename as the base",
#     )

#     args = parser.parse_args()

#     # ------------------------------------------------------------
#     # Parameter set
#     # ------------------------------------------------------------
#     Lamba_CutOff, Gs, m0 = variable_map[args.state]

#     # Vector coupling
#     Gv = 1e-5 * Gs

#     aS = args.aS
#     aV = args.aV
#     aD = args.aD

#     DivergentCutOff = 20000.0

#     print()
#     print("============================================================")
#     print(" Non-local NJL diquark comparison")
#     print("============================================================")
#     print(f" state          = {args.state}")
#     print(f" Lambda         = {Lamba_CutOff:.6f} MeV")
#     print(f" Gs             = {Gs:.12e} MeV^-2")
#     print(f" Gv             = {Gv:.12e} MeV^-2")
#     print(f" m0             = {m0:.6f} MeV")
#     print(f" T              = {args.T:.6f} MeV")
#     print(f" aS             = {aS}")
#     print(f" aV             = {aV}")
#     print(f" aD             = {aD}")
#     print("============================================================")
#     print()

#     # ------------------------------------------------------------
#     # mu grid
#     # ------------------------------------------------------------
#     mu_values = np.arange(
#         args.mumin,
#         args.mumax + 0.5 * args.mustep,
#         args.mustep,
#     )

#     # ------------------------------------------------------------
#     # Natural-unit conversion
#     # ------------------------------------------------------------
#     hbarc = 197.3269804  # MeV fm
#     conversion_factor = hbarc**3

#     # ============================================================
#     # Run both Gd cases
#     # ============================================================

#     Gd_cases = [
#         ("$G_d = G_s$", 1.0),
#         ("$G_d = 10^{-5}G_s$", 1.0e-5),
#     ]

#     results_all = {}

#     for label, Gd_ratio in Gd_cases:

#         # --------------------------------------------------------
#         # Set diquark coupling
#         # --------------------------------------------------------
#         Gd = Gd_ratio * Gs

#         print()
#         print("------------------------------------------------------------")
#         print(f"Running case: {label}")
#         print(f"Gd/Gs = {Gd_ratio:.6e}")
#         print(f"Gd   = {Gd:.12e} MeV^-2")
#         print("------------------------------------------------------------")

#         # --------------------------------------------------------
#         # Solve mean-field equations
#         # --------------------------------------------------------
#         results = scan_mu(
#             args.T,
#             mu_values,
#             a1=aS,
#             a2=aV,
#             a3=aD,
#         )

#         sigma = results[:, 0]
#         omega = results[:, 1]
#         Delta = results[:, 2]

#         # --------------------------------------------------------
#         # Thermodynamic potential
#         # --------------------------------------------------------
#         Omega = np.empty_like(
#             mu_values,
#             dtype=float,
#         )

#         NumberDensity = np.empty_like(
#             mu_values,
#             dtype=float,
#         )

#         for i, mu in enumerate(mu_values):

#             x = [
#                 sigma[i],
#                 omega[i],
#                 Delta[i],
#             ]

#             Omega[i] = Potential_NJL_Diquark(
#                 x,
#                 args.T,
#                 mu,
#             )

#             NumberDensity[i] = Number_Density_NJL_Diquark(
#                 x,
#                 args.T,
#                 mu,
#             )

#         # --------------------------------------------------------
#         # Pressure
#         # --------------------------------------------------------
#         Pressure = -Omega

#         # --------------------------------------------------------
#         # Vacuum pressure
#         # --------------------------------------------------------
#         if np.isclose(mu_values[0], 0.0):

#             P0 = Pressure[0]

#         else:

#             P0 = Pressure[0]

#             print(
#                 "WARNING: mu grid does not start at 0. "
#                 "Using P(mu_min) as P0."
#             )

#         # --------------------------------------------------------
#         # Vacuum-subtracted pressure
#         # --------------------------------------------------------
#         PressureSubtracted = Pressure - P0

#         # --------------------------------------------------------
#         # Energy density
#         #
#         # epsilon = -(P-P0) + mu*n
#         # --------------------------------------------------------
#         EnergyDensity = (
#             mu_values * NumberDensity
#             - PressureSubtracted
#         )

#         # --------------------------------------------------------
#         # Convert to MeV/fm^3 and fm^-3
#         # --------------------------------------------------------
#         Pressure_fm = (
#             PressureSubtracted / conversion_factor
#         )

#         NumberDensity_fm = (
#             NumberDensity / conversion_factor
#         )

#         EnergyDensity_fm = (
#             EnergyDensity / conversion_factor
#         )

#         # --------------------------------------------------------
#         # Store everything
#         # --------------------------------------------------------
#         results_all[Gd_ratio] = {
#             "label": label,
#             "sigma": sigma,
#             "omega": omega,
#             "Delta": Delta,
#             "Omega": Omega,
#             "Pressure": Pressure,
#             "PressureSubtracted": PressureSubtracted,
#             "NumberDensity": NumberDensity,
#             "EnergyDensity": EnergyDensity,
#             "Pressure_fm": Pressure_fm,
#             "NumberDensity_fm": NumberDensity_fm,
#             "EnergyDensity_fm": EnergyDensity_fm,
#             "P0": P0,
#         }

#         print(f"P0 = {P0:.8e} MeV^4")

#     # ============================================================
#     # Window 1
#     #
#     # Pressure
#     # Number density
#     # Energy density
#     # ============================================================

#     fig1, ax = plt.subplots(
#         3,
#         1,
#         figsize=(9, 11),
#         sharex=True,
#     )

#     # ------------------------------------------------------------
#     # Colors
#     # ------------------------------------------------------------
#     colors = {
#         1.0: "tab:blue",
#         1.0e-5: "tab:red",
#     }

#     # ------------------------------------------------------------
#     # Plot both Gd cases
#     # ------------------------------------------------------------
#     for Gd_ratio, data in results_all.items():

#         label = data["label"]
#         color = colors[Gd_ratio]

#         # --------------------------------------------------------
#         # Pressure
#         # --------------------------------------------------------
#         ax[0].plot(
#             mu_values,
#             data["Pressure_fm"],
#             "-",
#             lw=2.0,
#             color=color,
#             label=label,
#         )

#         # --------------------------------------------------------
#         # Number density
#         # --------------------------------------------------------
#         ax[1].plot(
#             mu_values,
#             data["NumberDensity_fm"],
#             "-",
#             lw=2.0,
#             color=color,
#             label=label,
#         )

#         # --------------------------------------------------------
#         # Energy density
#         # --------------------------------------------------------
#         ax[2].plot(
#             mu_values,
#             data["EnergyDensity_fm"],
#             "-",
#             lw=2.0,
#             color=color,
#             label=label,
#         )

#     # ------------------------------------------------------------
#     # Pressure formatting
#     # ------------------------------------------------------------
#     ax[0].axhline(
#         0.0,
#         color="black",
#         lw=0.8,
#         alpha=0.5,
#     )

#     ax[0].set_ylabel(
#         r"$P-P_0$ [MeV/fm$^3$]"
#     )

#     ax[0].set_title(
#         r"Pressure"
#     )

#     ax[0].grid(True, alpha=0.3)
#     ax[0].legend()

#     # ------------------------------------------------------------
#     # Number density formatting
#     # ------------------------------------------------------------
#     ax[1].axhline(
#         0.0,
#         color="black",
#         lw=0.8,
#         alpha=0.5,
#     )

#     ax[1].set_ylabel(
#         r"$n$ [fm$^{-3}$]"
#     )

#     ax[1].set_title(
#         r"Number density"
#     )

#     ax[1].grid(True, alpha=0.3)
#     ax[1].legend()

#     # ------------------------------------------------------------
#     # Energy density formatting
#     # ------------------------------------------------------------
#     ax[2].axhline(
#         0.0,
#         color="black",
#         lw=0.8,
#         alpha=0.5,
#     )

#     ax[2].set_xlabel(
#         r"$\mu$ [MeV]"
#     )

#     ax[2].set_ylabel(
#         r"$\epsilon$ [MeV/fm$^3$]"
#     )

#     ax[2].set_title(
#         r"Energy density"
#     )

#     ax[2].grid(True, alpha=0.3)
#     ax[2].legend()

#     fig1.suptitle(
#         rf"Non-local NJL diquark thermodynamics: "
#         rf"$T={args.T:g}$ MeV, state {args.state}"
#     )

#     fig1.tight_layout()

#     # ============================================================
#     # Window 2
#     #
#     # Pressure vs energy density
#     # ============================================================

#     fig2, ax2 = plt.subplots(
#         figsize=(8, 7)
#     )

#     for Gd_ratio, data in results_all.items():

#         label = data["label"]
#         color = colors[Gd_ratio]

#         ax2.plot(
#             data["EnergyDensity_fm"],
#             data["Pressure_fm"],
#             "-",
#             lw=2.0,
#             color=color,
#             label=label,
#         )

#         ax2.scatter(
#             data["EnergyDensity_fm"],
#             data["Pressure_fm"],
#             s=12,
#             color=color,
#         )

#     ax2.axhline(
#         0.0,
#         color="black",
#         lw=0.8,
#         alpha=0.5,
#     )

#     ax2.axvline(
#         0.0,
#         color="black",
#         lw=0.8,
#         alpha=0.5,
#     )

#     ax2.set_xlabel(
#         r"$\epsilon$ [MeV/fm$^3$]"
#     )

#     ax2.set_ylabel(
#         r"$P-P_0$ [MeV/fm$^3$]"
#     )

#     ax2.set_title(
#         rf"Equation of state: "
#         rf"$T={args.T:g}$ MeV, state {args.state}"
#     )

#     ax2.grid(True, alpha=0.3)
#     ax2.legend()

#     fig2.tight_layout()

#     # ============================================================
#     # Save numerical data
#     # ============================================================

#     for Gd_ratio, data in results_all.items():

#         if Gd_ratio == 1.0:
#             gd_name = "GdGs"
#         else:
#             gd_name = "Gd1e-5Gs"

#         output_name = (
#             f"nonlocal_NJL_EOS_state{args.state}"
#             f"_T{args.T:g}_{gd_name}.csv"
#         )

#         output_data = np.column_stack([
#             mu_values,
#             data["sigma"],
#             data["omega"],
#             data["Delta"],
#             data["Omega"],
#             data["Pressure"],
#             data["PressureSubtracted"],
#             data["NumberDensity"],
#             data["EnergyDensity"],
#             data["Pressure_fm"],
#             data["NumberDensity_fm"],
#             data["EnergyDensity_fm"],
#         ])

#         np.savetxt(
#             output_name,
#             output_data,
#             delimiter=",",
#             header=(
#                 "mu,"
#                 "sigma,"
#                 "omega,"
#                 "Delta,"
#                 "Omega,"
#                 "Pressure,"
#                 "PressureSubtracted,"
#                 "NumberDensity,"
#                 "EnergyDensity,"
#                 "Pressure_MeVfm3,"
#                 "NumberDensity_fm3,"
#                 "EnergyDensity_MeVfm3"
#             ),
#             comments="",
#         )

#         print(
#             f"Results written to: {output_name}"
#         )

#     # ============================================================
#     # Save figures
#     # ============================================================

#     if args.save is not None:

#         root, ext = os.path.splitext(args.save)

#         if ext == "":
#             ext = ".png"

#         thermo_name = root + ext
#         eos_name = root + "_EOS" + ext

#         fig1.savefig(
#             thermo_name,
#             dpi=200,
#             bbox_inches="tight",
#         )

#         fig2.savefig(
#             eos_name,
#             dpi=200,
#             bbox_inches="tight",
#         )

#         print(
#             f"Thermodynamics plot written to: "
#             f"{thermo_name}"
#         )

#         print(
#             f"EOS plot written to: {eos_name}"
#         )

#     # ============================================================
#     # Show plots
#     # ============================================================

#     if args.show or args.save is None:
#         plt.show()
#     else:
#         plt.close(fig1)
#         plt.close(fig2)


# if __name__ == "__main__":
#     main()
