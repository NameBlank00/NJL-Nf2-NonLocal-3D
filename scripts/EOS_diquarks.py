#!/usr/bin/env python
"""Equation of state for the non-local NJL diquark model."""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))

import MF_Diquarks as mf


# ============================================================================
# Constants
# ============================================================================

HBARC = 197.3269804  # MeV fm


# ============================================================================
# Unit conversion
# ============================================================================

def mev4_to_mevfm3(x):
    """Convert MeV^4 -> MeV/fm^3."""
    return np.asarray(x) / HBARC**3


# ============================================================================
# Thermodynamic potential
# ============================================================================

def omega(mu, sol, T):
    """Thermodynamic potential in MeV^4."""
    return mf.Potential_NJL_Diquark(sol, T, mu)


# ============================================================================
# Pressure
# ============================================================================

def pressure(mu, sol, T, omega_vac):
    """Vacuum-subtracted pressure in MeV^4."""
    return -omega(mu, sol, T) + omega_vac


# ============================================================================
# Number density
# ============================================================================

def number_density(mu, sol, T, dmu=0.1):
    """Number density from n = dP/dmu.

    The mean fields are held fixed in the numerical derivative.
    At a converged mean-field solution this is sufficient because
    the thermodynamic potential is stationary with respect to the
    mean fields.
    """

    if mu == 0.0:
        P0 = -omega(mu, sol, T)
        P1 = -omega(mu + dmu, sol, T)
        return (P1 - P0) / dmu

    P_plus = -omega(mu + dmu, sol, T)
    P_minus = -omega(mu - dmu, sol, T)

    return (P_plus - P_minus) / (2.0*dmu)


# ============================================================================
# Energy density
# ============================================================================

def energy_density(mu, sol, T, omega_vac, dmu=0.1):
    """Vacuum-subtracted energy density in MeV^4."""

    P = pressure(
        mu,
        sol,
        T,
        omega_vac,
    )

    n = number_density(
        mu,
        sol,
        T,
        dmu=dmu,
    )

    return -P + mu*n


# ============================================================================
# Vacuum solution
# ============================================================================

def vacuum_solution(T, a1=5, a2=5, a3=5):
    """Calculate the reference vacuum thermodynamic potential."""

    sol = mf.Pot_Sol_NJL(
        T,
        0.0,
        a1=a1,
        a2=a2,
        a3=a3,
        warm_start=None,
    )

    omega_vac = omega(
        0.0,
        sol,
        T,
    )

    return sol, omega_vac


# ============================================================================
# EOS calculation
# ============================================================================

def calculate_eos(
    T,
    mu_values,
    a1=5,
    a2=5,
    a3=5,
    dmu=0.1,
):
    """Calculate the EOS along a chemical-potential scan."""

    vac_sol, omega_vac = vacuum_solution(
        T,
        a1=a1,
        a2=a2,
        a3=a3,
    )

    print()
    print("Vacuum solution:")
    print(
        f"  sigma = {vac_sol[0]:.8f} MeV"
    )
    print(
        f"  omega = {vac_sol[1]:.8f} MeV"
    )
    print(
        f"  Delta = {vac_sol[2]:.8f} MeV"
    )
    print(
        f"  Omega_vac = {omega_vac:.12e} MeV^4"
    )
    print()

    solutions = []
    pressures = []
    densities = []
    energies = []

    warm = vac_sol.copy()

    for i, mu in enumerate(mu_values):

        print(
            f"[{i+1:4d}/{len(mu_values):4d}] "
            f"mu={mu:8.2f} MeV",
            end="",
            flush=True,
        )

        try:
            sol = mf.Pot_Sol_NJL(
                T,
                mu,
                a1=a1,
                a2=a2,
                a3=a3,
                warm_start=warm,
            )

        except RuntimeError:
            sol = mf.Pot_Sol_NJL(
                T,
                mu,
                a1=a1,
                a2=a2,
                a3=a3,
                warm_start=None,
            )

        warm = sol.copy()

        P = pressure(
            mu,
            sol,
            T,
            omega_vac,
        )

        n = number_density(
            mu,
            sol,
            T,
            dmu=dmu,
        )

        epsilon = -P + mu*n

        solutions.append(sol)
        pressures.append(P)
        densities.append(n)
        energies.append(epsilon)

        print(
            f"  sigma={sol[0]:9.3f}"
            f"  omega={sol[1]:9.3f}"
            f"  Delta={sol[2]:9.3f}"
            f"  P={mev4_to_mevfm3(P):10.4f}"
            f"  eps={mev4_to_mevfm3(epsilon):10.4f}"
        )

    return (
        np.asarray(solutions),
        np.asarray(pressures),
        np.asarray(densities),
        np.asarray(energies),
        omega_vac,
        vac_sol,
    )

# ============================================================================
# Main
# ============================================================================
# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Cold equation of state of the non-local NJL diquark mean-field model\n"
            "(gap solver and Omega from MF_Diquarks.py), at a HARDCODED T = 2 MeV.\n\n"
            "Scans quark mu = arange(mumin, mumax + mustep/2, mustep) with warm starts\n"
            "and computes\n"
            "  P   = -[Omega(mu) - Omega(T=2, mu=0)]\n"
            "  n   = dP/dmu  (central difference with step --dmu, mean fields frozen)\n"
            "  eps = -P + mu*n\n"
            "converted to MeV/fm^3 (divided by (hbar c)^3); points with |P| < 1e-7\n"
            "MeV/fm^3 are set to P = eps = 0, and c_s^2 = dP/deps by np.gradient.\n"
            "Shows two plot windows (P, eps vs mu; P(eps) and dP/deps).\n"
            "Parameter sets come from MF_Diquarks.variable_map. Units: mu in MeV.\n\n"
            "With --save writes ./EOS_state<state>_T2_gv<gv>_gd<gd>.txt (current\n"
            "working directory; columns eps[MeV/fm^3], P[MeV/fm^3], dP/deps)."
        ),
        epilog=(
            "examples:\n"
            "  python EOS_diquarks.py\n"
            "  python EOS_diquarks.py --state 5 --gv 0.5 --gd 0.75 --mumax 800 --mustep 10 --save\n"
            "  python EOS_diquarks.py --state 6 --aS 6 --aV 6 --aD 6 --save\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )
    parser.add_argument("--state", type=str, default="5", choices=sorted(mf.variable_map.keys()),
                        help="Parameter set (Lambda, Gs, m0) from MF_Diquarks.variable_map "
                             "(independent of --aS/--aV/--aD).")
    parser.add_argument("--mumin", type=float, default=0.0,
                        help="First quark chemical potential in MeV.")
    parser.add_argument("--mumax", type=float, default=600.0,
                        help="Last quark chemical potential in MeV (included).")
    parser.add_argument("--mustep", type=float, default=20.0,
                        help="Chemical-potential step in MeV (also the resolution "
                             "of dP/deps).")
    parser.add_argument("--gv", type=float, default=1.0,
                        help="Vector coupling ratio Gv/Gs. (Here it IS used; "
                             "MF_Diquarks.py's own CLI hardcodes 0.5.)")
    parser.add_argument("--gd", type=float, default=1.0,
                        help="Diquark coupling ratio Gd/Gs. (MF_Diquarks.py's own "
                             "CLI hardcodes 0.75.)")
    parser.add_argument("--aS", type=int, default=5,
                        help=f"Scalar form-factor index G(p): 0=contact, 1=sharp cutoff, 2,3,4,5=Lorentzian 1/(1+(p/Lambda)^n) with n=20,10,6,4, 6=Gaussian.")
    parser.add_argument("--aV", type=int, default=5,
                        help="Vector form-factor index V(p); same convention as --aS.")
    parser.add_argument("--aD", type=int, default=5,
                        help="Diquark form-factor index D(p); same convention as --aS.")
    parser.add_argument("--dmu", type=float, default=0.1,
                        help="Finite-difference step in MeV for n = dP/dmu "
                             "(forward difference at mu = 0).")
    parser.add_argument("--save", action="store_true",
                        help="Also write eps, P, dP/deps to "
                             "./EOS_state<state>_T2_gv<gv>_gd<gd>.txt.")
    args = parser.parse_args()

    T = 2.0  # MeV

    mf.Lamba_CutOff, mf.Gs, mf.m0 = mf.variable_map[args.state]
    mf.Gv = args.gv*mf.Gs
    mf.Gd = args.gd*mf.Gs
    mf.aS = args.aS
    mf.aV = args.aV
    mf.aD = args.aD
    mf.DivergentCutOff = 20000.0

    print()
    print("============================================================")
    print(" Non-local NJL diquark EOS")
    print("============================================================")
    print(f" state       = {args.state}")
    print(f" T           = {T:.2f} MeV")
    print(f" Lambda      = {mf.Lamba_CutOff:.6f} MeV")
    print(f" Gs          = {mf.Gs:.12e} MeV^-2")
    print(f" Gv/Gs       = {mf.Gv/mf.Gs:.4f}")
    print(f" Gd/Gs       = {mf.Gd/mf.Gs:.4f}")
    print(f" m0          = {mf.m0:.6f} MeV")
    print(f" aS          = {mf.aS}")
    print(f" aV          = {mf.aV}")
    print(f" aD          = {mf.aD}")
    print("============================================================")
    print()

    mu_values = np.arange(
        args.mumin,
        args.mumax + 0.5*args.mustep,
        args.mustep,
    )

    solutions, P, n, epsilon, omega_vac, vac_sol = calculate_eos(
        T,
        mu_values,
        a1=args.aS,
        a2=args.aV,
        a3=args.aD,
        dmu=args.dmu,
    )

    P_fm = mev4_to_mevfm3(P)
    epsilon_fm = mev4_to_mevfm3(epsilon)

    # ========================================================================
    # Numerical cleanup
    #
    # If the pressure is sufficiently close to zero, treat the point as
    # exactly vacuum: set BOTH P and epsilon to zero.
    # ========================================================================

    P_ZERO_TOL = 1e-7

    zero_mask = np.abs(P_fm) < P_ZERO_TOL
    P_fm[zero_mask] = 0.0
    epsilon_fm[zero_mask] = 0.0

    # Numerical derivative dP/d epsilon
    dP_dE = np.gradient(P_fm, epsilon_fm)

    # ========================================================================
    # Save P(epsilon) if requested
    # ========================================================================

    if args.save:
        filename = (
            f"EOS_state{args.state}"
            f"_T{T:g}"
            f"_gv{args.gv:g}"
            f"_gd{args.gd:g}.txt"
        )

        data = np.column_stack([
            epsilon_fm,
            P_fm,
            dP_dE,
        ])

        np.savetxt(
            filename,
            data,
            fmt="%.10e",
            header="epsilon[MeV/fm^3]  P[MeV/fm^3]  dP/dE",
        )

        print(f"EOS data saved to: {filename}")

    # ========================================================================
    # WINDOW 1: P(mu) and epsilon(mu)
    # ========================================================================

    fig1, ax1 = plt.subplots(1, 2, figsize=(12, 5))

    ax1[0].plot(
        mu_values,
        P_fm,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:blue",
    )
    ax1[0].axhline(0.0, color="black", lw=0.8)
    ax1[0].set_xlabel(r"$\mu$ [MeV]")
    ax1[0].set_ylabel(r"$P$ [MeV/fm$^3$]")
    ax1[0].set_title(rf"Pressure, $T={T:g}$ MeV")
    ax1[0].grid(True, alpha=0.3)

    ax1[1].plot(
        mu_values,
        epsilon_fm,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:red",
    )
    ax1[1].axhline(0.0, color="black", lw=0.8)
    ax1[1].set_xlabel(r"$\mu$ [MeV]")
    ax1[1].set_ylabel(r"$\epsilon$ [MeV/fm$^3$]")
    ax1[1].set_title(rf"Energy density, $T={T:g}$ MeV")
    ax1[1].grid(True, alpha=0.3)

    fig1.suptitle(
        rf"Non-local NJL diquark, $T={T:g}$ MeV, state {args.state}"
    )
    fig1.tight_layout()

    # ========================================================================
    # WINDOW 2: P(epsilon) and dP/d epsilon(epsilon)
    # ========================================================================

    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5))

    ax2[0].plot(
        epsilon_fm,
        P_fm,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:green",
    )
    ax2[0].axhline(0.0, color="black", lw=0.8)
    ax2[0].set_xlabel(r"$\epsilon$ [MeV/fm$^3$]")
    ax2[0].set_ylabel(r"$P$ [MeV/fm$^3$]")
    ax2[0].set_title(rf"$P(\epsilon)$, $T={T:g}$ MeV")
    ax2[0].grid(True, alpha=0.3)

    ax2[1].plot(
        epsilon_fm,
        dP_dE,
        "o-",
        ms=3,
        lw=1.5,
        color="tab:purple",
    )
    ax2[1].axhline(
        1.0/3.0,
        color="black",
        lw=0.8,
        ls="--",
        alpha=0.6,
        label=r"$1/3$",
    )
    ax2[1].axhline(
        0.0,
        color="black",
        lw=0.8,
        alpha=0.5,
    )
    ax2[1].set_xlabel(r"$\epsilon$ [MeV/fm$^3$]")
    ax2[1].set_ylabel(r"$dP/d\epsilon$")
    ax2[1].set_title(rf"$dP/d\epsilon$, $T={T:g}$ MeV")
    ax2[1].grid(True, alpha=0.3)
    ax2[1].legend()

    fig2.suptitle(
        rf"Non-local NJL EOS, state {args.state}"
    )
    fig2.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
