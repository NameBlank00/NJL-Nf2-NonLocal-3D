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

import SU2Diquark as M  # noqa: E402
import nonlocal_phaseshift as nl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="5", choices=sorted(nl.variable_map))
    ap.add_argument("--T", type=float, default=180.0)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--q", type=float, default=0.0)
    ap.add_argument("--aS", type=float, default=5.0)
    ap.add_argument("--aV", type=float, default=5.0)
    ap.add_argument("--aD", type=float, default=5.0)
    ap.add_argument("--gv", type=float, default=0.0001)
    ap.add_argument("--gd", type=float, default=1.0)
    ap.add_argument("--zmax", type=float, default=6500.0)
    args = ap.parse_args()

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
    print(f"# wrote {csv}")
    print(f"# wrote {png}")


if __name__ == "__main__":
    main()
