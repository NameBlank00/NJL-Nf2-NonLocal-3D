#!/usr/bin/env python
"""Non-local diquark phase shift phi(E) at fixed momentum q (default q=0).

Uses the ported ImPi_D4 (SU2Diquark) on a z-grid, then the same
piecewise-linear Kramers-Kronig transform and
phi = -atan2(-ImPi, 1/(2 Gd) - RePi_KK) as the ported C++ per-q pipeline.
Gap solution and Polyakov fugacities come from nonlocal_phaseshift.py
(ported from SU2-NJL/ipy/Non-Local.ipynb).
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
sys.path.insert(0, HERE)

import nonlocal_phaseshift as nl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Non-local PNJL diquark phase shift phi(z) at a single total momentum q.\n\n"
            "1. PNJL gap equations (nonlocal_phaseshift.Pot_Sol, T0 = 270 MeV and\n"
            "   form-factor index 5 hardcoded) -> l, lbar, sigma, omega -> fugacities.\n"
            "2. ImPi_D4 from the compiled SU2Diquark module on a symmetric z-grid\n"
            "   (step 10 MeV to 1500, 25 MeV to 3000, 100 MeV to --zmax) for the\n"
            "   three fugacity pairs 12, 13, 23.\n"
            "3. Piecewise-linear Kramers-Kronig -> RePi_KK, and\n"
            "   phi = -atan2(-ImPi, 1/(2 Gd) - RePi_KK).\n\n"
            "Writes into the scripts directory (overwriting, name depends only on q):\n"
            "  phaseshift_q<q>.csv  columns z, Im_<pair>, ReKK_<pair>, phi_<pair>\n"
            "  phaseshift_q<q>.png  phi(z) and ImPi(z) for 0 <= z <= 3000 MeV (--save-plot)\n"
            "Requires the SU2Diquark SWIG module (../lib, dev2 env; build with CMake).\n"
            "Units: T, mu, q, z in MeV."
        ),
        epilog=(
            "examples:\n"
            "  python plot_phaseshift_q0.py\n"
            "  python plot_phaseshift_q0.py --T 200 --mu 100 --q 300\n"
            "  python plot_phaseshift_q0.py --state 5 --T 180 --gd 0.75 --zmax 8000\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )
    ap.add_argument("--state", default="5", choices=sorted(nl.variable_map),
                    help="Parameter set (Lambda, Gs, m0) from "
                         "nonlocal_phaseshift.variable_map.")
    ap.add_argument("--T", type=float, default=180.0,
                    help="Temperature in MeV.")
    ap.add_argument("--mu", type=float, default=0.0,
                    help="Quark chemical potential in MeV.")
    ap.add_argument("--q", type=float, default=0.0,
                    help="Total diquark 3-momentum q in MeV (also sets the "
                         "output file names).")
    ap.add_argument("--aS", type=float, default=5.0,
                    help="Scalar form-factor index passed to ImPi_D4 only "
                         "(the gap solve always uses index 5).")
    ap.add_argument("--aV", type=float, default=5.0,
                    help="Vector form-factor index passed to ImPi_D4 only.")
    ap.add_argument("--aD", type=float, default=5.0,
                    help="Diquark form-factor index passed to ImPi_D4 only.")
    ap.add_argument("--gv", type=float, default=0.0001,
                    help="Vector coupling ratio Gv/Gs (enters the gap equations).")
    ap.add_argument("--gd", type=float, default=1.0,
                    help="Diquark coupling ratio Gd/Gs (enters only "
                         "phi via 1/(2 Gd)).")
    ap.add_argument("--zmax", type=float, default=6500.0,
                    help="Half-width of the symmetric z-grid in MeV; the KK "
                         "transform needs ImPi over its full support.")
    ap.add_argument("--save-plot", action="store_true",
                    help="also write phaseshift_q<q>.png (off by default; "
                         "the CSV is always written)")
    args = ap.parse_args()

    import SU2Diquark as M  # compiled SWIG module (../lib); imported after
                            # argument parsing so --help works without it

    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[args.state]
    nl.Gv = args.gv * nl.Gs
    nl.Gd = args.gd * nl.Gs
    Gd = nl.Gd
    T, mu, q = args.T, args.mu, args.q

    print(f"# state={args.state}  Lambda={nl.Lamba_CutOff}  Gs={nl.Gs:.6e}  m0={nl.m0}  "
          f"T={T}  mu={mu}  q={q}")

    t0 = time.perf_counter()
    x = np.asarray(nl.Pot_Sol(T, mu, 270.0), dtype=float)
    l, lbar, sigma, omega = x
    y = [complex(v) for v in nl.roots(l, lbar)]
    print(f"# gap: l={l:.6f} lbar={lbar:.6f} sigma={sigma:.4f} omega={omega:.4g} "
          f"({time.perf_counter()-t0:.1f}s)")
    print(f"# fugacities: {y[0]:.4f}, {y[1]:.4f}, {y[2]:.4f}")

    # z-grid: fine near the structure, coarse far out (KK needs the full support)
    z_pos = np.concatenate([np.arange(10, 1500, 10.0),
                            np.arange(1500, 3000, 25.0),
                            np.arange(3000, args.zmax + 1, 100.0)])
    z = np.concatenate([-z_pos[::-1], z_pos])
    print(f"# z-grid: {len(z)} points")

    pairs = {"12": (y[0], y[1]), "13": (y[0], y[2]), "23": (y[1], y[2])}
    results = {}

    for tag, (y1, y2) in pairs.items():
        t0 = time.perf_counter()
        Im = np.array([M.ImPi_D4(args.aS, args.aV, args.aD, float(zz), q, T, mu,
                                 sigma, omega, y1, y2, nl.Lamba_CutOff, nl.m0,
                                 False, True) for zz in z])

        # Kramers-Kronig: identical piecewise-linear formula to the C++ port
        eps = 1e-9
        dz_seg = np.diff(z)
        m_seg = np.diff(Im) / dz_seg
        b_seg = Im[:-1]
        ReKK = np.empty_like(Im)
        for i, ze in enumerate(z):
            zsafe = ze
            jj = np.searchsorted(z, ze)
            for zc in (z[max(jj - 1, 0)], z[min(jj, len(z) - 1)]):
                if abs(zsafe - zc) < eps:
                    zsafe += eps
            ReKK[i] = np.sum(m_seg * dz_seg +
                             (b_seg + m_seg * (zsafe - z[:-1])) *
                             np.log(np.abs((z[1:] - zsafe) / (z[:-1] - zsafe)))) / np.pi

        phi = -np.arctan2(-Im, 1.0 / (2.0 * Gd) - ReKK)
        results[tag] = (Im, ReKK, phi)
        print(f"# pair {tag}: ImPi in [{Im.min():.3e}, {Im.max():.3e}]  "
              f"({time.perf_counter()-t0:.1f}s)")

    out = np.column_stack([z] + [c for tag in pairs for c in results[tag]])
    hdr = "z," + ",".join(f"Im_{t},ReKK_{t},phi_{t}" for t in pairs)
    csv = os.path.join(HERE, f"phaseshift_q{args.q:g}.csv")
    np.savetxt(csv, out, delimiter=",", header=hdr, comments="")
    print(f"# wrote {csv}")
    if not args.save_plot:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for tag in pairs:
        Im, ReKK, phi = results[tag]
        axes[0].plot(z, phi, label=f"pair {tag}")
        axes[1].plot(z, Im, label=f"pair {tag}")
    axes[0].set_xlabel("E [MeV]")
    axes[0].set_ylabel(r"$\phi(E)$")
    axes[0].set_title(rf"Non-local diquark phase shift, q={args.q:g}, T={T:g}, $\mu$={mu:g}")
    axes[0].set_xlim(0, 3000)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].legend()
    axes[1].set_xlabel("E [MeV]")
    axes[1].set_ylabel(r"Im$\,\Pi(E)$")
    axes[1].set_xlim(0, 3000)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].legend()
    fig.tight_layout()
    png = os.path.join(HERE, f"phaseshift_q{args.q:g}.png")
    fig.savefig(png, dpi=150)
    print(f"# wrote {png}")


if __name__ == "__main__":
    main()
