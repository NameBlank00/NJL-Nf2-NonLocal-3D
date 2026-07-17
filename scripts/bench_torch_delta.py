#!/usr/bin/env python
"""Benchmark and validate TorchDeltaCalculator against the GSL reference.

Run in the `torch` conda env (torch + MPS). Requires scripts/delta_reference.npz
produced by dump_delta_reference.py (dev2 env).

Reports:
- accuracy of ImPi and delta vs GSL on the reference (z, P) grid,
- wall time for the FULL production grid on cpu and mps vs extrapolated GSL,
- overlay plot delta(z) at the reference P values.
"""

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from TorchDeltaCalculator import TorchDeltaCalculator  # noqa: E402


def make_calc(ref, device, **kw):
    return TorchDeltaCalculator(
        sigma=float(ref['sigma']), omega=float(ref['omega']),
        fugacities=ref['fugacities'],
        Lambda=float(ref['Lambda']), Gs=float(ref['Gs']), m0=float(ref['m0']),
        T=float(ref['T']), mu=float(ref['mu']),
        a_S=float(ref['a']), a_V=float(ref['a']), a_D=float(ref['a']),
        Gd=float(ref['Gd']), device=device, **kw)


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def main():
    ref = np.load(os.path.join(HERE, "delta_reference.npz"))
    z_grid = ref['z_grid']
    P_ref = ref['P_ref']
    P_full = ref['P_full']
    t_gsl_point = float(ref['t_per_point'])

    devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])

    # ------------------------------------------------------------------
    # Accuracy vs GSL (reference P subset)
    # ------------------------------------------------------------------
    print("=" * 70)
    print("ACCURACY vs GSL reference (pair 12)")
    scale = np.abs(ref['im_pi']).max()
    for device in devices:
        calc = make_calc(ref, device)
        im = calc.im_pi(z_grid, P_ref).cpu().numpy()
        dl = calc.phase_shift(z_grid, P_ref).cpu().numpy()
        rel_im = np.abs(im - ref['im_pi']) / scale
        abs_dl = np.abs(dl - ref['delta'])
        print(f"  {device:4s}: ImPi rel-to-peak: median {np.median(rel_im):.2e} "
              f"max {rel_im.max():.2e} | delta abs: median {np.median(abs_dl):.2e} "
              f"max {abs_dl.max():.2e} rad")

    # ------------------------------------------------------------------
    # Convergence check (cpu, float64): refine grids, compare to defaults
    # ------------------------------------------------------------------
    calc_hi = make_calc(ref, 'cpu', N_p=768, N_k=128, dz_deposit=0.5)
    im_hi = calc_hi.im_pi(z_grid, P_ref).cpu().numpy()
    calc_lo = make_calc(ref, 'cpu')
    im_lo = calc_lo.im_pi(z_grid, P_ref).cpu().numpy()
    print(f"  internal convergence (default vs refined): "
          f"max rel-to-peak {np.abs(im_hi - im_lo).max() / scale:.2e}")

    # ------------------------------------------------------------------
    # Speed: full production grid (N_P x N_z), end-to-end phase shift
    # ------------------------------------------------------------------
    print("=" * 70)
    print(f"SPEED, full grid: {len(P_full)} P x {len(z_grid)} z "
          f"= {len(P_full) * len(z_grid)} points (end-to-end delta)")
    t_gsl_full = t_gsl_point * len(P_full) * len(z_grid)
    print(f"  C++/GSL (1 thread, extrapolated from {t_gsl_point*1e3:.2f} ms/pt): "
          f"{t_gsl_full:8.1f} s   1.0x")

    for device in devices:
        calc = make_calc(ref, device)
        _ = calc.phase_shift(z_grid, P_full[:4])   # warm-up / JIT / plan caches
        sync(device)
        t0 = time.perf_counter()
        delta_full = calc.phase_shift(z_grid, P_full)
        sync(device)
        dt = time.perf_counter() - t0
        print(f"  torch {device:4s}: {dt:8.3f} s   {t_gsl_full/dt:8.0f}x   "
              f"(output {tuple(delta_full.shape)})")

    # ------------------------------------------------------------------
    # Overlay plot
    # ------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = devices[-1]
    calc = make_calc(ref, device)
    dl = calc.phase_shift(z_grid, P_ref).cpu().numpy()

    fig, ax = plt.subplots(figsize=(9, 6))
    for ip, P in enumerate(P_ref):
        line, = ax.plot(z_grid, ref['delta'][ip], lw=3, alpha=0.35,
                        label=f"GSL, P={P:g}")
        ax.plot(z_grid, dl[ip], '--', lw=1, color=line.get_color(),
                label=f"torch/{device}, P={P:g}")
    ax.set_xlim(0, 4000)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel("E [MeV]")
    ax.set_ylabel(r"$\delta(E, P)$")
    ax.set_title("Non-local diquark phase shift: GSL vs TorchDeltaCalculator")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "torch_delta_compare.png")
    fig.savefig(out, dpi=150)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
