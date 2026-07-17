#!/usr/bin/env python
"""Dump the GSL reference for the torch benchmark (run in conda env dev2).

Computes ImPi_D4 and the phase shift on the benchmark grid at the validated
physics point (T=300, mu=0, state 5, a=5, pair 12), with per-point timing,
and saves everything to scripts/delta_reference.npz.
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
sys.path.insert(0, HERE)

import SU2Diquark as M  # noqa: E402
import nonlocal_phaseshift as nl  # noqa: E402

T, MU, T0 = 300.0, 0.0, 270.0
A = 5.0
STATE = "5"

# Full production P grid (student's q-grid) — torch will run all of it.
P_full = np.concatenate([np.arange(0, 1000 + 1, 50.0),
                         np.arange(1100, 2000 + 1, 100.0),
                         np.arange(2300, 3000 + 1, 200.0)])
# GSL reference on a P subset (cost); timing extrapolates to the full grid.
P_ref = np.array([0.0, 300.0, 600.0, 1200.0, 2400.0, 3000.0])

# z grid: graded like the analysis scripts, ~400 points
z_pos = np.concatenate([np.arange(25, 1500, 25.0),
                        np.arange(1500, 3000, 60.0),
                        np.arange(3000, 6500 + 1, 250.0)])
z_grid = np.concatenate([-z_pos[::-1], z_pos])


def main():
    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[STATE]
    nl.Gv = 1e-4 * nl.Gs
    nl.Gd = 1.0 * nl.Gs

    x = np.asarray(nl.Pot_Sol(T, MU, T0), dtype=float)
    l, lbar, sigma, omega = x
    y = [complex(v) for v in nl.roots(l, lbar)]
    print(f"# gap: l={l:.6f} sigma={sigma:.4f} omega={omega:.4g}")
    print(f"# fugacities: {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}")

    y1, y2 = y[0], y[1]  # pair 12

    im_pi = np.zeros((len(P_ref), len(z_grid)))
    t0 = time.perf_counter()
    for ip, P in enumerate(P_ref):
        t1 = time.perf_counter()
        for iz, z in enumerate(z_grid):
            im_pi[ip, iz] = M.ImPi_D4(A, A, A, float(z), float(P), T, MU,
                                      sigma, omega, y1, y2,
                                      nl.Lamba_CutOff, nl.m0, False, True)
        print(f"# P={P:7.1f}: {time.perf_counter()-t1:6.2f}s")
    t_total = time.perf_counter() - t0
    n_points = im_pi.size
    t_per_point = t_total / n_points
    print(f"# GSL: {n_points} points in {t_total:.1f}s -> {t_per_point*1e3:.2f} ms/point")
    print(f"# extrapolated full grid ({len(P_full)}x{len(z_grid)}): "
          f"{t_per_point * len(P_full) * len(z_grid):.1f}s")

    # Reference phase shift via the validated KK + atan2 path (numpy)
    Gd = nl.Gd
    delta = np.zeros_like(im_pi)
    eps = 1e-9
    for ip in range(len(P_ref)):
        Im = im_pi[ip]
        dz_seg = np.diff(z_grid)
        m_seg = np.diff(Im) / dz_seg
        b_seg = Im[:-1]
        rekk = np.empty_like(Im)
        for i, ze in enumerate(z_grid):
            zsafe = ze + eps  # every eval point is a knot
            rekk[i] = np.sum(m_seg * dz_seg +
                             (b_seg + m_seg * (zsafe - z_grid[:-1])) *
                             np.log(np.abs((z_grid[1:] - zsafe) / (z_grid[:-1] - zsafe)))) / np.pi
        delta[ip] = -np.arctan2(-Im, 1.0 / (2.0 * Gd) - rekk)

    out = os.path.join(HERE, "delta_reference.npz")
    np.savez(out,
             T=T, mu=MU, sigma=sigma, omega=omega,
             fugacities=np.array(y, dtype=complex),
             Lambda=nl.Lamba_CutOff, Gs=nl.Gs, m0=nl.m0, Gd=Gd, a=A,
             P_ref=P_ref, P_full=P_full, z_grid=z_grid,
             im_pi=im_pi, delta=delta,
             t_per_point=t_per_point)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
