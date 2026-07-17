#!/usr/bin/env python
"""Numeric convergence of P_diq and chi2 vs each quadrature node count.

Sweeps one knob at a time (others held at production values):
    n_gl : Gauss-Legendre nodes per q-panel (outer q integral), up to 512
    N_p  : radial Gauss-Legendre nodes in ImPi, up to 3072
    N_k  : angular Gauss-Legendre nodes in ImPi, up to 256
    dz   : deposit bin width [MeV], down to 0.25

at T = 160 (below), 220 (at), 300 (above the transition), mu = 0 and 20
(so chi2 converges too). Deviations are reported against the finest point
of each sweep. Run in the `torch` conda env (uses MPS).
"""

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch_thermo_diquark as thermo  # noqa: E402

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
T_SAMPLES = [160.0, 220.0, 300.0]
DMU = 20.0

BASE = dict(n_gl=64, N_p=768, N_k=64, dz=1.0)
SWEEPS = {
    'n_gl': [32, 64, 128, 256, 512],
    'N_p': [192, 384, 768, 1536, 3072],
    'N_k': [16, 32, 64, 128, 256],
    'dz': [4.0, 2.0, 1.0, 0.5, 0.25],
}


def pressure(point, cfg):
    return thermo.diquark_pressure(
        point, device=DEVICE, n_gl=cfg['n_gl'], N_p=cfg['N_p'],
        N_k=cfg['N_k'], dz_deposit=cfg['dz']).real


def main():
    # Gap solutions once per (T, mu)
    points = {}
    for T in T_SAMPLES:
        points[(T, 0.0)] = thermo.solve_point(T, 0.0)[0]
        points[(T, DMU)] = thermo.solve_point(T, DMU)[0]

    results = {}   # (knob, value, T) -> (P, chi2)
    for knob, values in SWEEPS.items():
        print(f"\n=== sweep {knob} (others at {BASE}) ===")
        for v in values:
            cfg = {**BASE, knob: v}
            for T in T_SAMPLES:
                t0 = time.perf_counter()
                P0 = pressure(points[(T, 0.0)], cfg)
                P1 = pressure(points[(T, DMU)], cfg)
                chi2 = 2 * (P1 - P0) / DMU**2 / T**2
                results[(knob, v, T)] = (P0, chi2)
                print(f"  {knob}={v:6g} T={T:5.0f}  P={P0:.8e}  "
                      f"chi2={chi2:+.6e}  [{time.perf_counter()-t0:.1f}s]")

    # ------------------------------------------------------------------
    # Report deviations from the finest value of each sweep
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CONVERGENCE: relative deviation from the finest point of each sweep")
    print(f"{'knob':>5} {'value':>6} | " +
          " | ".join(f"T={T:.0f}: dP/P, dchi2/chi2" for T in T_SAMPLES))
    for knob, values in SWEEPS.items():
        v_best = values[-1]
        for v in values:
            cells = []
            for T in T_SAMPLES:
                P, c = results[(knob, v, T)]
                Pb, cb = results[(knob, v_best, T)]
                cells.append(f"{abs(P/Pb-1):9.2e}, {abs(c/cb-1):9.2e}")
            print(f"{knob:>5} {v:>6g} | " + " | ".join(cells))
        print()

    # Convergence plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharey='row')
    for ic, (knob, values) in enumerate(SWEEPS.items()):
        v_best = values[-1]
        for T in T_SAMPLES:
            dP = [abs(results[(knob, v, T)][0] / results[(knob, v_best, T)][0] - 1)
                  for v in values[:-1]]
            dc = [abs(results[(knob, v, T)][1] / results[(knob, v_best, T)][1] - 1)
                  for v in values[:-1]]
            axes[0, ic].loglog(values[:-1], np.maximum(dP, 1e-12), 'o-', label=f"T={T:g}")
            axes[1, ic].loglog(values[:-1], np.maximum(dc, 1e-12), 'o-', label=f"T={T:g}")
        axes[0, ic].set_title(f"P vs {knob}")
        axes[1, ic].set_title(f"chi2 vs {knob}")
        for ax in (axes[0, ic], axes[1, ic]):
            ax.grid(alpha=0.3, which='both')
            ax.set_xlabel(knob)
        axes[0, ic].legend(fontsize=8)
    axes[0, 0].set_ylabel("|P/P_finest - 1|")
    axes[1, 0].set_ylabel("|chi2/chi2_finest - 1|")
    fig.suptitle("Convergence vs quadrature nodes (deviation from finest per sweep)")
    fig.tight_layout()
    out = os.path.join(HERE, "convergence_study.png")
    fig.savefig(out, dpi=140)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
