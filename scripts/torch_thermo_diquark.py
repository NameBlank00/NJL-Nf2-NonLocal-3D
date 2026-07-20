#!/usr/bin/env python
"""Diquark thermodynamics from the torch phase-shift pipeline (no Landau damping).

For each (T, mu): solve the non-local PNJL gap equations, build the phase
shift delta(z, q) with TorchDeltaCalculator (include_diag=False — Landau
damping excluded), and integrate the Beth-Uhlenbeck-like functional used in
the SU2-NJL notebook (integrate_and_export_Diquark_Sum):

    V_pair = 1/(4 pi^3) * int dq q^2 int dz  delta(z, q) * Re bose(z; y_i y_j)
    P_diq(T, mu) = Re sum over pairs {12, 13, 23} V_pair

Outputs P(T)/T^4 and the susceptibility chi2 = (1/T^2) d^2 P / d mu^2
(symmetric finite difference, exploiting P(mu) = P(-mu)).

Run in the `torch` conda env:
    python scripts/torch_thermo_diquark.py --validate    # check vs student CSV
    python scripts/torch_thermo_diquark.py               # full T-scan
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import nonlocal_phaseshift as nl  # gap solver + roots (SU2Diquark not needed)
from TorchDeltaCalculator import TorchDeltaCalculator, gauss_legendre_panels

PAIRS = ["12", "13", "23"]
MAX_MU_STEP_OVER_T = 0.1   # max |Δmu|/T per continuation step


def solve_point(T, mu, state="5", gv=1e-4, gd=1.0, T0=270.0, warm_start=None):
    """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""
    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[state]
    nl.Gv = gv * nl.Gs
    nl.Gd = gd * nl.Gs
    x = np.asarray(nl.Pot_Sol(T, mu, T0, warm_start=warm_start), dtype=float)
    l, lbar, sigma, omega = x
    y = [complex(v) for v in nl.roots(l, lbar)]
    return dict(sigma=sigma, omega=omega, fugacities=y,
                Lambda=nl.Lamba_CutOff, Gs=nl.Gs, m0=nl.m0,
                T=T, mu=mu, Gd=nl.Gd), x


def solve_point_continuation(T, mu, state="5", gv=1e-4, gd=1.0, T0=270.0,
                             warm_start=None, warm_mu=0.0):
    """Solve at ``mu`` using short, validated chemical-potential steps.

    If ``warm_start`` is None, first obtain a converged solution at mu=0 via
    cold start to establish the initial warm state.
    """
    if warm_start is None:
        # Anchor at mu=0 with cold start, then walk to mu
        anchor_pt, anchor_state = solve_point(T, 0.0, state=state, gv=gv,
                                              gd=gd, T0=T0, warm_start=None)
        if mu == 0.0:
            return anchor_pt, anchor_state
        state_out = anchor_state
        start_mu = 0.0
    else:
        state_out = warm_start
        start_mu = float(warm_mu)

    if mu == start_mu:
        point, state_out = solve_point(T, mu, state=state, gv=gv, gd=gd, T0=T0,
                                       warm_start=state_out)
        return point, state_out

    distance = abs(mu - start_mu)
    n_steps = max(1, int(np.ceil(distance / (MAX_MU_STEP_OVER_T * T))))
    point = None
    for step_mu in np.linspace(start_mu, mu, n_steps + 1)[1:]:
        point, state_out = solve_point(
            T, step_mu, state=state, gv=gv, gd=gd, T0=T0,
            warm_start=state_out,
        )
    return point, state_out


def bose_weight(z, T, y_prod, device, cdtype):
    """sgn(z) / (exp(|z|/T) * y1*y2 - 1), complex (as in the C++ z-integrands)."""
    y = torch.tensor(y_prod, device=device, dtype=cdtype)
    ex = torch.exp(torch.clamp(z.abs() / T, max=60.0)).to(cdtype)
    w = torch.sign(z).to(cdtype) / (ex * y - 1.0)
    # guards from z_integrand_Real/Imag
    w = torch.where(torch.isfinite(w.real) & torch.isfinite(w.imag),
                    w, torch.zeros_like(w))
    w = torch.where(w.abs() > 1e10, torch.zeros_like(w), w)
    return w


def diquark_pressure(point, device='mps', q_max=6000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False,
                     anti_distinct=True):
    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    calc = TorchDeltaCalculator(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit,
                                include_diag=False, include_mixed=True,
                                a_S=5, a_V=5, a_D=5, **point)
    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, q_max], n_gl, device, calc.dtype)

    T = point['T']
    y = point['fugacities']
    total = 0.0 + 0.0j
    per_q = {}
    q_chunk = 512  # bound peak memory of the (N_q, N_p, N_k) kinematics tensors
    for pair in PAIRS:
        I_q_parts = []
        for start in range(0, len(q), q_chunk):
            q_part = q[start:start + q_chunk]
            z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy(), pair=pair)
            # guard |phi| > 1e3 as in the reference z-integrand (never fires)
            delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)

            y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]
            w = bose_weight(z, T, y_prod, device, calc.complex_dtype)  # (N_z,)
            w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                            torch.zeros_like(w)[None, :])              # (1, N_z)

            integrand = delta.to(calc.complex_dtype) * w
            I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                             * (q_part**2).to(calc.complex_dtype))
        I_q = torch.cat(I_q_parts)                                     # (N_q,)
        V = (I_q * w_q.to(calc.complex_dtype)).sum() / (4 * np.pi**3)
        total += complex(V)
        if return_per_q:
            per_q[pair] = I_q.cpu().numpy()

    # Degeneracy: each fugacity pair integrates to exactly ONE bosonic d.o.f.
    # in the bound-state limit (verified vs the ideal boson gas). With quarks
    # and antiquarks as independent particles, diquarks and antidiquarks are
    # DISTINCT species -> each pair carries 2 d.o.f. Total d = 3 color x 2.
    # anti_distinct=False reproduces the student's original normalization
    # (used when validating against his CSV files).
    if anti_distinct:
        total = 2.0 * total
        per_q = {k: 2.0 * v for k, v in per_q.items()}

    if return_per_q:
        return total, q.cpu().numpy(), per_q
    return total


def validate(device):
    """Compare per-q integrals against the student's saved _qinterp.csv (T=300)."""
    point, _ = solve_point(300.0, 0.0)
    print(f"# gap: sigma={point['sigma']:.4f}  y2={point['fugacities'][1]:.4f}")
    total, q, per_q = diquark_pressure(point, device=device, q_max=3000.0,
                                       return_per_q=True, anti_distinct=False)
    B = '/Users/k.maslov/Numerics/SU2-NJL/ipy/integral_results.csv'
    for pair in PAIRS:
        d = np.loadtxt(f'{B}_{pair}_qinterp.csv', delimiter=',')
        # student's file: q on a 12.5-step interpolated grid; compare at our q nodes
        q_s, vr_s = d[:, 0], d[:, 1]
        mask = np.isin(q_s, q)
        ours = np.interp(q_s[mask], q, per_q[pair].real)
        scale = np.abs(vr_s).max()
        rel = np.abs(ours - vr_s[mask]) / scale
        print(f"# pair {pair}: per-q z-integral vs student qinterp: "
              f"median {np.median(rel):.2e}  max {rel.max():.2e} (rel to peak)")
    print(f"# V_total(T=300) = {total:.6g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--T", type=float, nargs="+",
                    default=list(np.arange(160.0, 401.0, 20.0)))
    ap.add_argument("--dmu", type=float, default=20.0)
    ap.add_argument("--N_p", type=int, default=384)
    ap.add_argument("--dz", type=float, default=1.0)
    ap.add_argument("--device", default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument("--out", default=os.path.join(HERE, "torch_diquark_thermo"))
    args = ap.parse_args()

    if args.validate:
        validate(args.device)
        return

    rows = []
    warm0 = warm1 = None  # warm starts chained along the T-scan, per mu branch
    for T in args.T:
        t0 = time.perf_counter()
        point0, warm0 = solve_point(T, 0.0, warm_start=warm0)
        l = warm0[0]
        P0 = diquark_pressure(point0, device=args.device, N_p=args.N_p,
                              dz_deposit=args.dz).real
        point1, warm1 = solve_point(T, args.dmu, warm_start=warm1)
        P1 = diquark_pressure(point1, device=args.device, N_p=args.N_p,
                              dz_deposit=args.dz).real
        # P(mu) = P(-mu) at mu=0  ->  chi2 = 2 (P(dmu) - P(0)) / dmu^2
        chi2 = 2.0 * (P1 - P0) / args.dmu**2 / T**2
        rows.append((T, l, point0['sigma'], P0, P0 / T**4, chi2))
        print(f"T={T:5.1f}  l={l:.4f}  sigma={point0['sigma']:8.3f}  "
              f"P={P0:.6e}  P/T^4={P0 / T**4:+.6f}  chi2={chi2:+.6e}  "
              f"[{time.perf_counter() - t0:.1f}s]")

    arr = np.array(rows)
    np.savetxt(args.out + ".csv", arr, delimiter=",",
               header="T,l,sigma,P_diq,P_over_T4,chi2", comments="")
    print(f"# wrote {args.out}.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(arr[:, 0], arr[:, 4], "o-")
    axes[0].set_xlabel("T [MeV]")
    axes[0].set_ylabel(r"$P_{\rm diq}/T^4$")
    axes[1].plot(arr[:, 0], arr[:, 5], "o-")
    axes[1].set_xlabel("T [MeV]")
    axes[1].set_ylabel(r"$\chi_2 = T^{-2}\,\partial^2 P/\partial\mu^2$")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    fig.suptitle("Non-local diquark thermodynamics (no Landau damping), torch/MPS")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"# wrote {args.out}.png")


if __name__ == "__main__":
    main()
