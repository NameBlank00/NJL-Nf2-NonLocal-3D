#!/usr/bin/env python
"""Resolution study: which (N_p, N_k, dz_deposit) reproduce adaptive GSL.

Sweeps each resolution knob around the default (N_p=384, N_k=64, dz=1.0),
comparing ImPi against the GSL reference (adaptive, tol 1e-5) on the
reference (z, P) grid, and reports the MPS runtime for the full P grid.

Run in the `torch` conda env after dump_delta_reference.py.
"""

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from TorchDeltaCalculator import TorchDeltaCalculator  # noqa: E402

ref = np.load(os.path.join(HERE, "delta_reference.npz"))
z_grid, P_ref, P_full = ref['z_grid'], ref['P_ref'], ref['P_full']
scale = np.abs(ref['im_pi']).max()
device = 'mps' if torch.backends.mps.is_available() else 'cpu'


def run(N_p=384, N_k=64, dz=1.0):
    calc = TorchDeltaCalculator(
        sigma=float(ref['sigma']), omega=float(ref['omega']),
        fugacities=ref['fugacities'], Lambda=float(ref['Lambda']),
        Gs=float(ref['Gs']), m0=float(ref['m0']), T=float(ref['T']),
        mu=float(ref['mu']), Gd=float(ref['Gd']),
        device=device, N_p=N_p, N_k=N_k, dz_deposit=dz)
    im = calc.im_pi(z_grid, P_ref).cpu().numpy()
    rel = np.abs(im - ref['im_pi']) / scale

    # steady-state timing on the full P grid
    calc.phase_shift(z_grid, P_full)
    if device == 'mps':
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        calc.phase_shift(z_grid, P_full)
    if device == 'mps':
        torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / 5
    return np.median(rel), np.quantile(rel, 0.99), rel.max(), dt


print(f"device={device}; error = |ImPi - GSL| / peak, over "
      f"{len(P_ref)}x{len(z_grid)} reference points; time = full "
      f"{len(P_full)}P x {len(z_grid)}z phase shift")
print(f"{'N_p':>5} {'N_k':>4} {'dz':>5} | {'median':>9} {'q99':>9} {'max':>9} | {'t [ms]':>7}")

baseline = dict(N_p=384, N_k=64, dz=1.0)
rows = [baseline]
for N_p in (96, 192, 768, 1536):
    rows.append({**baseline, 'N_p': N_p})
for N_k in (16, 32, 128):
    rows.append({**baseline, 'N_k': N_k})
for dz in (4.0, 2.0, 0.5):
    rows.append({**baseline, 'dz': dz})
rows.append(dict(N_p=768, N_k=128, dz=0.5))   # everything refined
rows.append(dict(N_p=192, N_k=32, dz=2.0))    # everything coarsened

for r in rows:
    med, q99, mx, dt = run(**r)
    print(f"{r['N_p']:>5} {r['N_k']:>4} {r['dz']:>5.1f} | {med:9.2e} {q99:9.2e} "
          f"{mx:9.2e} | {dt*1e3:7.1f}")
