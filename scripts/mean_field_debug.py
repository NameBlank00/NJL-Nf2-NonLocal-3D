#!/usr/bin/env python
"""Continuation scan and diagnostics for the non-local PNJL mean field.

The coarse susceptibility scan can feed a bad fsolve fallback into the next
chemical-potential point.  This script follows the converged solution with
small x = mu_B/T steps and records the residual before calculating pressure.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nonlocal_phaseshift as nl  # noqa: E402


def residual(T, mu, sol, T0):
    values = (
        nl.m_constraint_PNJL(sol, T, mu, T0),
        nl.mu_star_constraint_PNJL(sol, T, mu, T0),
        nl.l_constraint_PNJL(sol, T, mu, T0),
        nl.lbar_constraint_PNJL(sol, T, mu, T0),
    )
    return float(np.linalg.norm(values))


def scan_temperature(T, x_targets, dx, T0):
    x_targets = np.asarray(x_targets, dtype=float)
    x_grid = np.unique(np.r_[0.0, np.arange(dx, x_targets.max(), dx), x_targets])
    x_grid.sort()
    rows = []
    warm = None
    for x in x_grid:
        mu = x * T / 3.0
        sol = np.asarray(nl.Pot_Sol(T, mu, T0, warm_start=warm), dtype=float)
        r = residual(T, mu, sol, T0)
        omega = float(nl.Potential_PNJL(sol, T, mu, T0))
        rows.append((T, x, mu, *sol, -omega / T**4, r))
        if not np.isfinite(r) or r > 1e-2:
            raise RuntimeError(
                f"continuation failed at T={T:g}, x={x:g}: residual={r:.3e}, "
                f"solution={sol}"
            )
        warm = sol
    return np.asarray(rows)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Continuation scan / convergence diagnostic for the non-local PNJL mean\n"
            "field (nonlocal_phaseshift.Pot_Sol). For each temperature, walks\n"
            "x = mu_B/T = 0, dx, 2dx, ..., xmax (quark mu = x*T/3) using the previous\n"
            "solution as warm start, records (l, lbar, sigma, omega), -Omega/T^4 and\n"
            "the gap-equation residual, and aborts (RuntimeError) as soon as a\n"
            "residual exceeds 1e-2 or is non-finite.\n\n"
            "NOTE: Pot_Sol is called with its default form-factor index 5 for every\n"
            "--state, i.e. Lambda/Gs/m0 come from --state but G(p), V(p) are always the\n"
            "n=4 Lorentzian. Gd is set to Gs (unused by the mean field).\n\n"
            "Writes (no interactive window):\n"
            "  <out>.csv                    T,x,mu_q,l,lbar,sigma,omega,P_over_T4,residual\n"
            "  <out>_fields.png             l, lbar, sigma, omega vs x (--save-plot)\n"
            "  <out>_pressure_residual.png  -Omega/T^4 and residual vs x (--save-plot)\n"
            "P_over_T4 is -Omega/T^4 WITHOUT vacuum or mu=0 subtraction."
        ),
        epilog=(
            "examples:\n"
            "  python mean_field_debug.py\n"
            "  python mean_field_debug.py --temperatures 150 200 250 --xmax 3 --dx 0.1\n"
            "  python mean_field_debug.py --state 5 --gv 0.5 --out mf_state5_gv0.5\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )
    parser.add_argument("--temperatures", type=float, nargs="+",
                        default=[210, 230, 250, 270], metavar="T",
                        help="One or more temperatures in MeV; each is scanned "
                             "independently (cold start at x=0).")
    parser.add_argument("--dx", type=float, default=0.05,
                        help="Step in x = mu_B/T (quark mu step = dx*T/3). Also "
                             "sets the output grid 0..xmax.")
    parser.add_argument("--xmax", type=float, default=4.0,
                        help="Largest x = mu_B/T (largest quark mu = xmax*T/3).")
    parser.add_argument("--state", default="5", choices=sorted(nl.variable_map),
                        help="Parameter set (Lambda, Gs, m0) from "
                             "nonlocal_phaseshift.variable_map. Form factors "
                             "stay at index 5 regardless (see note above).")
    parser.add_argument("--T0", type=float, default=270.0,
                        help="Polyakov-loop potential parameter T0 in MeV.")
    parser.add_argument("--gv", type=float, default=1e-4,
                        help="Vector coupling ratio Gv/Gs.")
    parser.add_argument("--out", default=os.path.join(HERE, "mean_field_debug"),
                        metavar="PREFIX",
                        help="Output path prefix (no extension); '.csv', "
                             "'_fields.png', '_pressure_residual.png' are "
                             "appended ('.png' files only with --save-plot).")
    parser.add_argument("--save-plot", action="store_true",
                        help="also write <out>_fields.png and "
                             "<out>_pressure_residual.png (off by default; "
                             "the CSV is always written)")
    args = parser.parse_args()

    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[args.state]
    nl.Gv = args.gv * nl.Gs
    nl.Gd = nl.Gs
    x_targets = np.arange(0.0, args.xmax + 0.5 * args.dx, args.dx)
    scans = []
    for T in args.temperatures:
        scan = scan_temperature(T, x_targets, args.dx, args.T0)
        scans.append(scan)
        print(f"T={T:g}: {len(scan)} converged points, "
              f"max residual={scan[:, -1].max():.3e}")
    data = np.vstack(scans)
    np.savetxt(
        args.out + ".csv", data, delimiter=",",
        header="T,x,mu_q,l,lbar,sigma,omega,P_over_T4,residual",
        comments="",
    )
    print(f"# wrote {args.out}.csv")
    if not args.save_plot:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("l", "lbar", "sigma [MeV]", "omega [MeV]")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for T, group in zip(args.temperatures, scans):
        for ax, col, label in zip(axes.flat, range(3, 7), labels):
            ax.plot(group[:, 1], group[:, col], label=f"{T:g} MeV")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel(r"$x=\mu_B/T$")
    axes[1, 1].set_xlabel(r"$x=\mu_B/T$")
    axes[0, 0].legend()
    fig.suptitle("PNJL mean-field continuation scan")
    fig.tight_layout()
    fig.savefig(args.out + "_fields.png", dpi=180)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for T, group in zip(args.temperatures, scans):
        axes[0].plot(group[:, 1], group[:, 7], label=f"{T:g} MeV")
        axes[1].semilogy(group[:, 1], np.maximum(group[:, 8], 1e-30),
                         label=f"{T:g} MeV")
    axes[0].set_ylabel(r"$[P(\mu)-P(0)]/T^4$")
    axes[1].set_ylabel("gap-equation residual")
    for ax in axes:
        ax.set_xlabel(r"$x=\mu_B/T$")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Pressure and convergence diagnostics")
    fig.tight_layout()
    fig.savefig(args.out + "_pressure_residual.png", dpi=180)
    print(f"# wrote {args.out}_fields.png, "
          f"{args.out}_pressure_residual.png")


if __name__ == "__main__":
    main()
