#!/usr/bin/env python
"""Meson / diquark fluctuation pressures from the torch phase-shift pipeline.

Library part (imported by Fluc-Pressure.py, chi_fit_study.py,
convergence_study.py, regression_check.py, Mass.py):

  solve_point, solve_point_continuation
      gap solution at (T, mu) via MeanField_Potential.solve_point; returns
      (point, x) with point = calculator kwargs (+ "polyakov" flag) and
      x = (l, lbar, sigma, omega).
  Pion_pressure, Sigma_pressure, PionSigma_pressure, diquark_pressure
      Beth-Uhlenbeck pressures [MeV^4]
          P = d/(4 pi^3) int dq q^2 int dz delta(z, q) n_B(z)
      with delta from TorchDeltaCalculator on the uniform deposit grid
      (FFT Kramers-Kronig), |z| <= 6500 MeV, composite Gauss-Legendre in q
      (n_gl nodes per panel, panels at 750/1500/3000 MeV, cut-off 4000+20T
      or Lambda for a_S=0). Landau=True adds the diagonal (Landau-damping)
      terms; scheme=1/2 selects the form-factor routing. The diquark uses
      the discontinuity calculator with the three Polyakov fugacity pairs
      (merged by equivalent_pairs, pole-subtracted Bose weight) or, if
      point["polyakov"] is False, the dedicated NJL calculator.
  *_schemeI wrappers (scheme=1), diquarkExact_pressure(_schemeI),
  *_Negative_Holes_no_bose and Pion_pressure_NonThermal_schemeI
      older / diagnostic variants.

Command line (main): vacuum-subtracted pion integral vs temperature at
mu = 0 with Pion_pressure_NonThermal_schemeI -- see `--help`.
Run in the `torch` conda env:
    python scripts/torch_thermo_diquark.py --help
"""
from scipy.integrate import simpson

import argparse
import os
import sys
import time

import numpy as np
import torch

torch.cuda.empty_cache()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import MeanField_Potential as mf  # gap solver (single source; see solve_point)
from TorchDeltaCalculator import TorchPionCalculator, TorchSigmaCalculator, TorchPionSigmaCalculator, TorchDeltaCalculator,TorchDiquarkCalculator_NJL,TorchDiquarkDiscontinuityCalculator, TorchDeltaExactCalculator, gauss_legendre_panels
from TorchDeltaCalculator_SchemeI import TorchPionCalculator_schemeI, TorchSigmaCalculator_schemeI, TorchPionSigmaCalculator_schemeI, TorchDiquarkCalculator_NJL_schemeI, TorchDiquarkDiscontinuityCalculator_schemeI

PAIRS = ["12", "13", "23"]
MAX_MU_STEP_OVER_T = 0.1   # max |Δmu|/T per continuation step



def solve_point(T, mu, aS=5,aV=5,aD=5 , gv=1e-4, gd=1.0,
                T0=270.0, warm_start=None, polyakov=True):
    """Gap solution + fugacities at (T, mu). Returns (calculator kwargs, x).

    Single source of gap solutions: forwards to MeanField_Potential.solve_point
    (the solver Fluc-Pressure.py uses; the former nonlocal_phaseshift copy gave
    the same solutions to ~1e-11). Adds the "polyakov" flag, which selects the
    dedicated NJL calculator in diquark_pressure when polyakov=False.
    """
    point, x = mf.solve_point(T, mu, aS, aV, aD, gv=gv, gd=gd, T0=T0,
                              warm_start=warm_start, polyakov=polyakov)
    point["polyakov"] = polyakov
    return point, np.asarray(x, dtype=float)


def solve_point_continuation(T, mu, aS=5,aV=5,aD=5, gv=1e-4, gd=1.0, T0=270.0,
                             warm_start=None, warm_mu=0.0, polyakov=True):
    """Solve at ``mu`` using short, validated chemical-potential steps.

    If ``warm_start`` is None, first obtain a converged solution at mu=0 via
    cold start to establish the initial warm state.
    """
    if warm_start is None:
        # Anchor at mu=0 with cold start, then walk to mu
        anchor_pt, anchor_state = solve_point(T, 0.0, aS,aV,aD, gv=gv,
                                              gd=gd, T0=T0, warm_start=None, polyakov=polyakov)
        if mu == 0.0:
            return anchor_pt, anchor_state
        state_out = anchor_state
        start_mu = 0.0
    else:
        state_out = warm_start
        start_mu = float(warm_mu)

    if mu == start_mu:
        point, state_out = solve_point(T, mu,  aS,aV,aD, gv=gv, gd=gd, T0=T0,
                                       warm_start=state_out, polyakov=polyakov)
        return point, state_out

    distance = abs(mu - start_mu)
    n_steps = max(1, int(np.ceil(distance / (MAX_MU_STEP_OVER_T * T))))
    point = None
    for step_mu in np.linspace(start_mu, mu, n_steps + 1)[1:]:
        point, state_out = solve_point(
            T, step_mu, aS,aV,aD, gv=gv, gd=gd, T0=T0,
            warm_start=state_out, polyakov=polyakov,
        )
    return point, state_out







def equivalent_pairs(y, rtol=1e-12):
    """Group the fugacity pairs {12, 13, 23} that give the same pressure.

    A pair's contribution depends only on the SET {y_i, y_j} (occupations and
    Bose factor are symmetric in i<->j). Conjugating the set conjugates the
    deposited weight, which swaps D_+ and D_- and conjugates disc and the Bose
    factor, so V(conj set) = conj(V(set)). With the PNJL roots (y1 real,
    y3 = conj(y2)) pair 13 is the conjugate of 12; in NJL (y = 1, 1, 1) all
    three pairs are equal. Returns {representative: (n_equal, n_conjugate)},
    so that sum over pairs V = sum_rep n_equal*V_rep + n_conjugate*conj(V_rep).
    """
    def close(a, b):
        return abs(a - b) <= rtol * max(1.0, abs(a), abs(b))

    def same_set(a, b, c, d):
        return (close(a, c) and close(b, d)) or (close(a, d) and close(b, c))

    groups = {}
    for pair in PAIRS:
        a, b = y[int(pair[0]) - 1], y[int(pair[1]) - 1]
        for rep, (n_eq, n_cj) in groups.items():
            c, d = y[int(rep[0]) - 1], y[int(rep[1]) - 1]
            if same_set(a, b, c, d):
                groups[rep] = (n_eq + 1, n_cj)
                break
            if same_set(a, b, np.conj(c), np.conj(d)):
                groups[rep] = (n_eq, n_cj + 1)
                break
        else:
            groups[pair] = (1, 0)
    return groups


def bose_weight_normal(z, T):
    """
    Vacuum-subtracted Bose weight over the full real axis.

    For z > 0:
        n(z, y) = 1 / (exp(z/T) * y - 1)

    For z < 0:
        -n(-z, 1/y) = -1 / (exp(-z/T) / y - 1)
    """

    abs_z = z.abs()


    ex = torch.exp(torch.clamp(abs_z / T, max=60.0))

    w = torch.sign(z) / (ex - 1.0)

    # guards
    w = torch.where(
        torch.isfinite(w.real),
        w,
        torch.zeros_like(w)
    )

    w = torch.where(
        w.abs() > 1e10,
        torch.zeros_like(w),
        w
    )

    return w




def bose_weight(z, T, y_prod, device, cdtype):
    """
    Vacuum-subtracted Bose weight over the full real axis.

    For z > 0:
        n(z, y) = 1 / (exp(z/T) * y - 1)

    For z < 0:
        -n(-z, 1/y) = -1 / (exp(-z/T) / y - 1)
    """
    y = torch.tensor(y_prod, device=device, dtype=cdtype)

    abs_z = z.abs()

    # z > 0: use y
    # z < 0: use 1/y
    y_eff = torch.where(
        z >= 0,
        y,
        1.0 / y
    )

    ex = torch.exp(torch.clamp(abs_z / T, max=60.0)).to(cdtype)

    w = torch.sign(z).to(cdtype) / (ex * y_eff - 1.0)

    # guards
    w = torch.where(
        torch.isfinite(w.real) & torch.isfinite(w.imag),
        w,
        torch.zeros_like(w)
    )

    w = torch.where(
        w.abs() > 1e10,
        torch.zeros_like(w),
        w
    )

    return w









def bose_weight_subtracted(z, T, y_prod, z_window, device, cdtype):
    """Bose weight for the z-integral with its near-real pole handled exactly.

    w(z) = sgn(z) / (exp(|z|/T) y_eff - 1)  (y_eff = y for z > 0, 1/y for z < 0)
    has a pole at z_p = -T ln y. For real y != 1 (pair 23 in PNJL: y = |y_2|^2,
    1.00 ... 1.03) it sits a few MeV from z = 0 and moves with mu; a plain
    trapezoid sum samples 1/(z - z_p) at grid points whose distance to the
    pole changes with mu, giving O(1) jitter in P(mu) wherever delta(z_p) != 0
    (the Landau cut). The z-integral is therefore done as

        int delta w dz = trapz[(delta - delta(z_s)) w] + delta(z_s) * W,
        W = (PV) int_{-Zw}^{Zw} w dz   (closed form, below),

    with z_s = Re z_p. w also jumps at z = 0 for y != 1; the node value is set
    to the mean of the one-sided limits (exact trapezoid for a jump).
    For y = 1 (NJL / real fugacities) W = 0 and nothing changes.

    Returns (w_masked (1, N_z), i_s, f_s, W): w zero outside |z| <= z_window,
    linear-interpolation index/fraction of z_s on the grid, and W.
    """
    y = complex(y_prod)
    w = bose_weight(z, T, y, device, cdtype)
    i0 = int(torch.argmin(z.abs()))
    if abs(y - 1.0) > 1e-12 and abs(float(z[i0])) < 1e-9:
        w[i0] = (1.0 + y) / (2.0 * (y - 1.0))
    w = torch.where(z.abs() <= z_window, w, torch.zeros_like(w))[None, :]

    # closed-form (principal value) integral of w over [-Zw, Zw]
    e = np.exp(-z_window / T)
    if abs(y.imag) <= 1e-12 * abs(y):
        yr = y.real
        if abs(yr - 1.0) <= 1e-12:
            W = 0.0
        else:   # real y: log|.| gives the principal value across the pole
            W = T * (np.log(abs(1 - e / yr)) - np.log(abs(1 - 1 / yr))
                     - np.log(abs(1 - yr * e)) + np.log(abs(1 - yr)))
    else:       # complex y: no pole on the axis, principal logs are continuous
        W = T * (np.log(1 - e / y) - np.log(1 - 1 / y)
                 - np.log(1 - y * e) + np.log(1 - y))

    z_s = float(np.clip((-T * np.log(y)).real, -z_window, z_window))
    z0, dz = float(z[0]), float(z[1] - z[0])
    pos = min(max((z_s - z0) / dz, 0.0), len(z) - 2.0)
    i_s = int(np.floor(pos))
    return w, i_s, pos - i_s, complex(W)


def Pion_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False, Landau=False, scheme=2):

    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    debug_Iq = False

    T = point['T']
    total = 0.0
    per_q = {}

    pion_point = point.copy()
    pion_point.pop("fugacities", None)

    polyakov = point.get("polyakov", True)

    calc = TorchPionCalculator(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit, scheme=scheme,
                                include_diag=Landau, include_mixed=True,
                                **pion_point)

    
    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = 4000 + 20*T
    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))

    q, w_q = gauss_legendre_panels(
        q_panels, n_gl, device, calc.dtype
    )


    # Debug storage
    if debug_Iq:
        Iq_debug = {}

    q_chunk = 512  # bound peak memory of the (N_q, N_p, N_k) kinematics tensors

    I_q_parts = []
    for start in range(0, len(q), q_chunk):
        q_part = q[start:start + q_chunk]
        z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy())
        # guard |phi| > 1e3 as in the reference z-integrand (never fires)
        delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)

        w = bose_weight_normal(z, T)  # (N_z,)
        w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                        torch.zeros_like(w)[None, :])              # (1, N_z)

        integrand = delta * w
        I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                            * (q_part**2))
    I_q = torch.cat(I_q_parts)  

        
    # Save I(q) for this pair only when debugging
    if debug_Iq:
        Iq_debug = I_q.detach().cpu().numpy()
                                        # (N_q,)
    V = 3*(I_q * w_q).sum() / (4 * np.pi**3)
    total += complex(V)
    if return_per_q:
        per_q = I_q.cpu().numpy()

    if debug_Iq:
        np.savez(
            "debug_Iq.npz",
            q=q.cpu().numpy(),
            T=T,
        )

    if return_per_q:
        return total, q.cpu().numpy(), per_q
    return total













def Sigma_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False, Landau=False, scheme=2):

    """Sigma-meson (scalar q-qbar) pressure, TorchSigmaCalculator, coupling Gs:
    P_sigma = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    debug_Iq = False

    T = point['T']
    total = 0.0
    per_q = {}

    polyakov = point.get("polyakov", True)

    pion_point = point.copy()
    pion_point.pop("fugacities", None)

    calc = TorchSigmaCalculator(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit, scheme=scheme,
                                include_diag=Landau, include_mixed=True,
                                **pion_point)

    
    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = 4000 + 20*T
    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))

    q, w_q = gauss_legendre_panels(
        q_panels, n_gl, device, calc.dtype
    )


    # Debug storage
    if debug_Iq:
        Iq_debug = {}

    q_chunk = 512  # bound peak memory of the (N_q, N_p, N_k) kinematics tensors

    I_q_parts = []
    for start in range(0, len(q), q_chunk):
        q_part = q[start:start + q_chunk]
        z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy())
        # guard |phi| > 1e3 as in the reference z-integrand (never fires)
        delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)

        w = bose_weight_normal(z, T)  # (N_z,)
        w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                        torch.zeros_like(w)[None, :])              # (1, N_z)

        integrand = delta * w
        I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                            * (q_part**2))
    I_q = torch.cat(I_q_parts)  

        
    # Save I(q) for this pair only when debugging
    if debug_Iq:
        Iq_debug = I_q.detach().cpu().numpy()
                                        # (N_q,)
    V = (I_q * w_q).sum() / (4 * np.pi**3)
    total += V.item()
    if return_per_q:
        per_q = I_q.cpu().numpy()

    if debug_Iq:
        np.savez(
            "debug_Iq.npz",
            q=q.cpu().numpy(),
            T=T,
        )

    if return_per_q:
        return total, q.cpu().numpy(), per_q
    return total






def PionSigma_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                       N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False,
                       Landau=False, scheme=2, pion_degeneracy=3,
                       sigma_degeneracy=1):
    """Pion AND sigma pressures from one pass: returns (P_pion, P_sigma).

    Same result as calling Pion_pressure and Sigma_pressure (scheme=2) or
    Pion_pressure_schemeI and Sigma_pressure_schemeI (scheme=1) separately,
    but energies, occupations, deposit positions and quadrature weights are
    computed once for both channels (see TorchDeltaCalculator._PionSigmaMixin).

    P = d/(4 pi^3) int dq q^2 int dz delta(z, q) n_B(z), with the same q-grid,
    |z| <= 6500 window and trapezoid z-rule as the separate functions.

    Degeneracies: pion 3 (isospin triplet), sigma 1 (isosinglet).

    return_per_q=True returns (P_pion, P_sigma, q, I_q_pion, I_q_sigma).
    """
    T = point['T']
    calc_point = point.copy()
    calc_point.pop("fugacities", None)
    calc = TorchPionSigmaCalculator(device=device, N_p=N_p, N_k=N_k, dz_deposit=dz_deposit,
                      scheme=scheme,
                      include_diag=Landau, include_mixed=True, **calc_point)

    q_cutoff = point['Lambda'] if point['a_S'] == 0 else 4000 + 20 * T
    q_panels = sorted(set([0.0] + [e for e in (750.0, 1500.0, 3000.0) if q_cutoff > e]
                          + [q_cutoff]))
    q, w_q = gauss_legendre_panels(q_panels, n_gl, device, calc.dtype)

    with torch.inference_mode():
        z = calc.z_deposit
        w = bose_weight_normal(z, T)
        w = torch.where(z.abs() <= 6500.0, w, torch.zeros_like(w))[None, :]

        I_pi, I_sig = [], []
        q_chunk = 512
        for start in range(0, len(q), q_chunk):
            q_part = q[start:start + q_chunk]
            _, d_pi, d_sig = calc.phase_shift_deposit_grid_pion_sigma(q_part.cpu().numpy())
            for d, out in ((d_pi, I_pi), (d_sig, I_sig)):
                # guard |phi| > 1e3 as in the reference z-integrand (never fires)
                d = torch.where(d.abs() > 1e3, torch.zeros_like(d), d)
                out.append(torch.trapezoid(d * w, dx=calc.dz, dim=1) * q_part**2)
            del d_pi, d_sig
        I_pi, I_sig = torch.cat(I_pi), torch.cat(I_sig)

        P_pion = float(pion_degeneracy * (I_pi * w_q).sum() / (4 * np.pi**3))
        P_sigma = float(sigma_degeneracy * (I_sig * w_q).sum() / (4 * np.pi**3))

    if return_per_q:
        return (P_pion, P_sigma, q.cpu().numpy(),
                I_pi.cpu().numpy(), I_sig.cpu().numpy())
    return P_pion, P_sigma






def diquark_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False,
                     anti_distinct=True, Landau=False, merge_pairs=True,
                     pole_subtraction=True, scheme=2):

    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    debug_Iq = False

    T = point['T']
    # Bose weight 1/(e^{z/T} y_a y_b - 1) needs y = 1/x_a for a diquark of
    # colour phases x_a x_b (x_a = roots(l, lbar), quarks carry Phi = l).
    y = [1.0 / complex(v) for v in point['fugacities']]
    total = 0.0 + 0.0j
    per_q = {}

    polyakov = point.get("polyakov", True)

    diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    calc_class = TorchDiquarkCalculator_NJL if not polyakov else TorchDiquarkDiscontinuityCalculator

    calc = calc_class(device=device, N_p=N_p, N_k=N_k,
                      dz_deposit=dz_deposit, scheme=scheme,
                      include_diag=Landau, include_mixed=True, **diquark_point)

    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = 4000 + 20 * T
    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)
    if q_cutoff > 1500.0:
        q_panels.append(1500.0)
    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)
    q_panels = sorted(set(q_panels))

    q, w_q = gauss_legendre_panels(q_panels, n_gl, device, calc.dtype)

    if debug_Iq:
        Iq_debug = {}

    # NJL through Fluc-Pressure.py: MeanField_Potential points carry no
    # "polyakov" key, so they take the discontinuity path below with y = 1
    # (one pair, x3 by equivalent_pairs). That is deliberate: it uses the same
    # frame/quadrature as PNJL, so NJL vs PNJL differ only by the Polyakov loop.
    # The dedicated NJL calculator (point["polyakov"] = False) is ~1.9x faster
    # and agrees to ~5e-4 (frame-dependent quadrature), but mixing the two
    # would put a method offset into NJL/PNJL comparisons and existing CSVs.
    if not polyakov:
        pair_weights = {"12": (1, 0)}
    elif merge_pairs and not return_per_q:
        # compute each group of equivalent pairs once (exact; see
        # equivalent_pairs): 2 pairs instead of 3 for the PNJL roots
        pair_weights = equivalent_pairs(y)
    else:
        pair_weights = {pair: (1, 0) for pair in PAIRS}
    pairs_to_run = list(pair_weights)
    # PNJL: q-chunks match the calculator's P-chunk so the (pair-independent)
    # kinematics cached for a chunk are reused by all pairs.
    q_chunk = calc.chunk_size if polyakov else 512

    with torch.inference_mode():
        z = calc.z_deposit
        in_window = z.abs()[None, :] <= 6500.0
        if polyakov:
            w_pair = {}
            for pair in pairs_to_run:
                y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]
                if pole_subtraction:
                    w_pair[pair] = bose_weight_subtracted(
                        z, T, y_prod, 6500.0, device, calc.complex_dtype)
                else:   # legacy: plain trapezoid over the raw weight
                    w = bose_weight(z, T, y_prod, device, calc.complex_dtype)
                    w_pair[pair] = (torch.where(in_window, w[None, :],
                                                torch.zeros_like(w)[None, :]),
                                    0, 0.0, 0j)
        else:
            w = bose_weight_normal(z, T)
            w_normal = torch.where(in_window, w[None, :],
                                   torch.zeros_like(w)[None, :])

        I_q_parts = {pair: [] for pair in pairs_to_run}
        for start in range(0, len(q), q_chunk):
            q_part = q[start:start + q_chunk]
            q_np = q_part.cpu().numpy()
            for pair in pairs_to_run:
                if polyakov:
                    _, delta = calc.disc_diquark_deposit_grid(q_np, pair=pair)
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    delta = delta.to(calc.complex_dtype)
                    w, i_s, f_s, W = w_pair[pair]
                    if W != 0 or pole_subtraction:
                        # singularity subtraction (see bose_weight_subtracted)
                        d_s = delta[:, i_s] * (1 - f_s) + delta[:, i_s + 1] * f_s
                        I = (torch.trapezoid((delta - d_s[:, None]) * w, dx=calc.dz, dim=1)
                             + d_s * W)
                    else:
                        I = torch.trapezoid(delta * w, dx=calc.dz, dim=1)
                    I_q_parts[pair].append(I * (q_part**2).to(calc.complex_dtype))
                    integrand = I
                else:
                    _, delta = calc.phase_shift_deposit_grid(q_np)
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    integrand = delta * w_normal
                    I_q_parts[pair].append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                                           * q_part**2)
                del delta, integrand

        for pair in pairs_to_run:
            I_q = torch.cat(I_q_parts[pair])

            if debug_Iq:
                Iq_debug[pair] = I_q.detach().cpu().numpy()

            if polyakov:
                V = complex((I_q * w_q.to(calc.complex_dtype)).sum() / (4 * np.pi**3))
                n_eq, n_cj = pair_weights[pair]
                total += n_eq * V + n_cj * V.conjugate()
            else:
                V = (I_q * w_q).sum() / (4 * np.pi**3)
                total += float(V)

            if return_per_q:
                per_q[pair] = I_q.cpu().numpy()

    if debug_Iq:
        np.savez(
            "debug_Iq.npz",
            q=q.cpu().numpy(),
            T=T,
            **{f"Iq_{pair[0]}_{pair[1]}": Iq
               for pair, Iq in Iq_debug.items()}
        )

    if anti_distinct:
        total = 2.0 * total
        per_q = {k: 2.0 * v for k, v in per_q.items()}

    if not polyakov:
        total = 3 * total

    if return_per_q:
        return total, q.cpu().numpy(), per_q

    return total




def diquark_pressure_Negative_Holes_no_bose(
        point,
        device='mps',
        q_max=10000.0,
        n_gl=64,
        N_p=384,
        N_k=64,
        dz_deposit=1.0,
        return_per_q=False,
        anti_distinct=True):

    """
    Phase-shift integral without any Bose weighting.

    Computes

        P_diq =
            Re sum_pairs 1/(4 pi^3)
            int dq q^2 int dz delta(z,q)

    with no bose_weight factor.

    delta is evaluated on the calculator's uniform deposit grid using
    the FFT Kramers-Kronig phase shift.

    The z-integral is restricted to |z| <= 6500, matching the
    reference window used in the original function.

    The q-integral uses a composite Gauss-Legendre rule.
    """

    debug_Iq = False

    T = point['T']
    # Bose weight 1/(e^{z/T} y_a y_b - 1) needs y = 1/x_a for a diquark of
    # colour phases x_a x_b (x_a = roots(l, lbar), quarks carry Phi = l).
    y = [1.0 / complex(v) for v in point['fugacities']]

    total = 0.0 + 0.0j
    per_q = {}

    # ============================================================
    # DIQUARK CALCULATOR
    # ============================================================

    diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    calc = TorchDiquarkCalculator_NJL(
        device=device,
        N_p=N_p,
        N_k=N_k,
        dz_deposit=dz_deposit,
        include_diag=False,
        include_mixed=True,
        **diquark_point
    )

    # ============================================================
    # Q GRID
    # ============================================================

    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = q_max

    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))


    q, w_q = gauss_legendre_panels(
        q_panels,
        n_gl,
        device,
        calc.dtype
    )

    # ============================================================
    # DEBUG STORAGE
    # ============================================================

    if debug_Iq:
        Iq_debug = {}

    # Bound peak memory of the (N_q, N_p, N_k) tensors
    q_chunk = 512

    pairs_to_run = (
        ["12"]
        if point.get("polyakov", True) is False
        else PAIRS
    )

    # ============================================================
    # PHASE-SHIFT INTEGRAL
    # ============================================================

    with torch.inference_mode():

        for pair in pairs_to_run:

            I_q_parts = []

            for start in range(0, len(q), q_chunk):

                q_part = q[start:start + q_chunk]

                z, delta = calc.phase_shift_deposit_grid(
                    q_part.cpu().numpy()
                )

                # Guard |delta| > 1e3 as in the original function
                delta = torch.where(
                    delta.abs() > 1e3,
                    torch.zeros_like(delta),
                    delta
                )

                # ------------------------------------------------
                # NO BOSE WEIGHT
                #
                # Original:
                #
                # w = bose_weight(...)
                # integrand = delta * w
                #
                # Now simply:
                # ------------------------------------------------

                z_mask = (z >= -6000.0) & (z <= 6000.0)

                delta_window = torch.where(
                    z_mask[None, :],
                    delta,
                    torch.zeros_like(delta)
                )

                # Integral:
                #
                # I(q) = int_{-6500}^{6500} dz delta(z,q)
                #
                I_q_parts.append(
                    torch.trapezoid(
                        torch.abs(delta_window),
                        dx=calc.dz,
                        dim=1
                    )
                    * (q_part**2).to(calc.dtype)
                )

            I_q = torch.cat(I_q_parts)

            # ----------------------------------------------------
            # Debug storage
            # ----------------------------------------------------

            if debug_Iq:
                Iq_debug[pair] = (
                    I_q.detach().cpu().numpy()
                )

            # ----------------------------------------------------
            # q integral
            # ----------------------------------------------------

            V = (
                I_q.to(calc.complex_dtype)
                * w_q.to(calc.complex_dtype)
            ).sum() / (4 * np.pi**3)

            total += complex(V)

            if return_per_q:
                per_q[pair] = I_q.cpu().numpy()

    # ============================================================
    # DEBUG SAVE
    # ============================================================

    if debug_Iq:
        np.savez(
            "debug_Iq.npz",
            q=q.cpu().numpy(),
            T=T,
            **{
                f"Iq_{pair[0]}_{pair[1]}": Iq
                for pair, Iq in Iq_debug.items()
            }
        )

    # ============================================================
    # DEGENERACY
    # ============================================================

    # Each fugacity pair corresponds to one bosonic d.o.f.
    # With quarks and antiquarks treated as independent:
    # diquarks + antidiquarks -> factor of 2.

    if anti_distinct:
        total = 2.0 * total
        per_q = {
            k: 2.0 * v
            for k, v in per_q.items()
        }

    # Non-Polyakov case: 3 color degeneracy
    if not point.get("polyakov", True):
        total = 3 * total

    # ============================================================
    # RETURN
    # ============================================================

    if return_per_q:
        return total, q.cpu().numpy(), per_q

    return total









def Pion_pressure_Negative_Holes_no_bose(
        point,
        device='mps',
        q_max=10000.0,
        n_gl=64,
        N_p=384,
        N_k=64,
        dz_deposit=1.0,
        return_per_q=False,
        anti_distinct=True):

    """
    Phase-shift integral without any Bose weighting.

    Computes

        P_diq =
            Re sum_pairs 1/(4 pi^3)
            int dq q^2 int dz delta(z,q)

    with no bose_weight factor.

    delta is evaluated on the calculator's uniform deposit grid using
    the FFT Kramers-Kronig phase shift.

    The z-integral is restricted to |z| <= 6500, matching the
    reference window used in the original function.

    The q-integral uses a composite Gauss-Legendre rule.
    """

    total = 0.0 + 0.0j
    per_q = {}

    # ============================================================
    # DIQUARK CALCULATOR
    # ============================================================

    # diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    #TorchDeltaCalculator    
    diquark_point = point.copy()
    diquark_point.pop("fugacities", None)

    calc = TorchPionCalculator(
        device=device,
        N_p=N_p,
        N_k=N_k,
        dz_deposit=dz_deposit,
        include_diag=False,
        include_mixed=True,
        **diquark_point
    )

    # ============================================================
    # Q GRID
    # ============================================================

    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = q_max

    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))


    q, w_q = gauss_legendre_panels(
        q_panels,
        n_gl,
        device,
        calc.dtype
    )

   # ============================================================
    # PHASE-SHIFT INTEGRAL
    # ============================================================

    q_chunk = 512
    I_q_parts = []

    with torch.inference_mode():

        for start in range(0, len(q), q_chunk):

            q_part = q[start:start + q_chunk]

            z, delta = calc.phase_shift_deposit_grid(
                q_part.cpu().numpy()
            )

            # Guard |delta| > 1e3
            delta = torch.where(
                delta.abs() > 1e3,
                torch.zeros_like(delta),
                delta
            )

            # Restrict the z integration window
            z_mask = (z >= -6000.0) & (z <= 0.0)

            delta_window = torch.where(
                z_mask[None, :],
                delta,
                torch.zeros_like(delta)
            )

            # I(q) = q^2 * int dz |delta(z,q)|
            I_q_parts.append(
                torch.trapezoid(
                    delta_window,
                    dx=calc.dz,
                    dim=1
                )
                * q_part.square().to(calc.dtype)
            )

        I_q = torch.cat(I_q_parts)

    # ============================================================
    # Q INTEGRAL
    # ============================================================

    V = (
        I_q.to(calc.complex_dtype)
        * w_q.to(calc.complex_dtype)
    ).sum() / (4 * np.pi**3)

    total += complex(V)

    # ============================================================
    # DEGENERACY
    # ============================================================

    total *= 3

    # ============================================================
    # RETURN
    # ============================================================

    if return_per_q:
        return total, q.cpu().numpy(), I_q.cpu().numpy()

    return -total









def Sigma_pressure_Negative_Holes_no_bose(
        point,
        device='mps',
        q_max=10000.0,
        n_gl=64,
        N_p=384,
        N_k=64,
        dz_deposit=1.0,
        return_per_q=False,
        anti_distinct=True):

    """
    Phase-shift integral without any Bose weighting.

    Computes

        P_diq =
            Re sum_pairs 1/(4 pi^3)
            int dq q^2 int dz delta(z,q)

    with no bose_weight factor.

    delta is evaluated on the calculator's uniform deposit grid using
    the FFT Kramers-Kronig phase shift.

    The z-integral is restricted to |z| <= 6500, matching the
    reference window used in the original function.

    The q-integral uses a composite Gauss-Legendre rule.
    """

    total = 0.0 + 0.0j
    per_q = {}

    # ============================================================
    # DIQUARK CALCULATOR
    # ============================================================

    # diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    #TorchDeltaCalculator    
    diquark_point = point.copy()
    diquark_point.pop("fugacities", None)

    calc = TorchPionCalculator(
        device=device,
        N_p=N_p,
        N_k=N_k,
        dz_deposit=dz_deposit,
        include_diag=False,
        include_mixed=True,
        **diquark_point
    )

    # ============================================================
    # Q GRID
    # ============================================================

    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = q_max

    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))


    q, w_q = gauss_legendre_panels(
        q_panels,
        n_gl,
        device,
        calc.dtype
    )

   # ============================================================
    # PHASE-SHIFT INTEGRAL
    # ============================================================

    q_chunk = 512
    I_q_parts = []

    with torch.inference_mode():

        for start in range(0, len(q), q_chunk):

            q_part = q[start:start + q_chunk]

            z, delta = calc.phase_shift_deposit_grid(
                q_part.cpu().numpy()
            )

            # Guard |delta| > 1e3
            delta = torch.where(
                delta.abs() > 1e3,
                torch.zeros_like(delta),
                delta
            )

            # Restrict the z integration window
            z_mask = (z >= -6000.0) & (z <= 0.0)

            delta_window = torch.where(
                z_mask[None, :],
                delta,
                torch.zeros_like(delta)
            )

            # I(q) = q^2 * int dz |delta(z,q)|
            I_q_parts.append(
                torch.trapezoid(
                    delta_window,
                    dx=calc.dz,
                    dim=1
                )
                * q_part.square().to(calc.dtype)
            )

        I_q = torch.cat(I_q_parts)

    # ============================================================
    # Q INTEGRAL
    # ============================================================

    V = (
        I_q.to(calc.complex_dtype)
        * w_q.to(calc.complex_dtype)
    ).sum() / (4 * np.pi**3)

    total += complex(V)

    # ============================================================
    # DEGENERACY
    # ============================================================

    total *= 1

    # ============================================================
    # RETURN
    # ============================================================

    if return_per_q:
        return total, q.cpu().numpy(), I_q.cpu().numpy()

    return -total





def diquarkExact_pressure(
    point, device='mps', q_max=10000.0, n_gl=64, N_p=384, N_k=64,
    dz_deposit=1.0, return_per_q=False, anti_distinct=True, terms=False
):
    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz Disc * bose."""
    debug_Iq = False
    T = point['T']
    # Bose weight 1/(e^{z/T} y_a y_b - 1) needs y = 1/x_a for a diquark of
    # colour phases x_a x_b (x_a = roots(l, lbar), quarks carry Phi = l).
    y = [1.0 / complex(v) for v in point['fugacities']]
    total = 0.0 + 0.0j
    per_q = {}
    term_re = {}
    term_im = {}


    diquark_point = point.copy()
    diquark_point.pop("l", None)
    diquark_point.pop("lbar", None)
    #diquark_point.pop("polyakov", None)

    calc = TorchDiquarkDiscontinuityCalculator(
        device=device, N_p=N_p, N_k=N_k,
        dz_deposit=dz_deposit,
        include_diag=False,
        include_mixed=True,
        **diquark_point
    )

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T],
        n_gl, device, calc.dtype
    )

    q_chunk = 512
    pairs_to_run = ["12"] if point.get("polyakov", True) is False else PAIRS

    with torch.inference_mode():
        for pair in pairs_to_run:
            I_q_parts = []
            I_q_re_parts = []
            I_q_im_parts = []

            for start in range(0, len(q), q_chunk):
                q_part = q[start:start + q_chunk]
                z = calc.z_deposit

                disc = calc.disc_diquark(z, q_part, pair=pair)
                if isinstance(disc, tuple):
                    disc = disc[-1]

                disc = torch.where(
                    disc.abs() > 1e3,
                    torch.zeros_like(disc),
                    disc
                )

                y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]

                w = bose_weight(
                    z, T, y_prod, device, calc.complex_dtype
                )

                w = torch.where(
                    z.abs()[None, :] <= 6500.0,
                    w[None, :],
                    torch.zeros_like(w)[None, :]
                )

                # The two separate terms:
                #
                #   Re(n_b) Re(Disc)
                #   - Im(n_b) Im(Disc)
                #
                integrand_re = w.real * disc.real
                integrand_im = -w.imag * disc.imag

                I_q_re_parts.append(
                    torch.trapezoid(
                        integrand_re,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

                I_q_im_parts.append(
                    torch.trapezoid(
                        integrand_im,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

                # Original complex result, retained for terms=False
                I_q_parts.append(
                    torch.trapezoid(
                        disc * w,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

            I_q_re = torch.cat(I_q_re_parts)
            I_q_im = torch.cat(I_q_im_parts)

            if terms:
                # Integrate over q separately   
                V_re = (
                    I_q_re * w_q
                ).sum() / (4 * np.pi**3)

                V_im = (
                    I_q_im * w_q
                ).sum() / (4 * np.pi**3)

                term_re[pair] = V_re.item()
                term_im[pair] = V_im.item()

            else:
                I_q = torch.cat(I_q_parts)

                V = (
                    I_q * w_q.to(calc.complex_dtype)
                ).sum() / (4 * np.pi**3)

                total += complex(V)

                if return_per_q:
                    per_q[pair] = I_q.cpu().numpy()

    if terms:
        if anti_distinct:
            term_re = {k: 2.0 * v for k, v in term_re.items()}
            term_im = {k: 2.0 * v for k, v in term_im.items()}

        if not point.get("polyakov", True):
            term_re = {k: 3.0 * v for k, v in term_re.items()}
            term_im = {k: 3.0 * v for k, v in term_im.items()}

        # Include the final 1/2 factor from the original function
        term_re = {k: v for k, v in term_re.items()}
        term_im = {k: v for k, v in term_im.items()}

        return {
            "Re_nb_Re_Disc": term_re,
            "-Im_nb_Im_Disc": term_im,
            "total": {
                k: term_re[k] + term_im[k]
                for k in term_re
            }
        }

    if anti_distinct:
        total = 2.0 * total
        per_q = {k: 2.0 * v for k, v in per_q.items()}

    if not point.get("polyakov", True):
        total = 3.0 * total
        per_q = {k: 3.0 * v for k, v in per_q.items()}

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

























def Pion_pressure_schemeI(point, *args, **kwargs):
    """Pion_pressure with scheme=1 (one form factor per quark leg)."""
    return Pion_pressure(point, *args, scheme=1, **kwargs)



def Sigma_pressure_schemeI(point, *args, **kwargs):
    """Sigma_pressure with scheme=1 (one form factor per quark leg)."""
    return Sigma_pressure(point, *args, scheme=1, **kwargs)



def diquark_pressure_schemeI(point, *args, **kwargs):
    """diquark_pressure with scheme=1 (one form factor per quark leg)."""
    return diquark_pressure(point, *args, scheme=1, **kwargs)



def diquarkExact_pressure_schemeI(
    point, device='mps', q_max=10000.0, n_gl=64, N_p=384, N_k=64,
    dz_deposit=1.0, return_per_q=False, anti_distinct=True, terms=False
):
    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz Disc * bose."""
    debug_Iq = False
    T = point['T']
    # Bose weight 1/(e^{z/T} y_a y_b - 1) needs y = 1/x_a for a diquark of
    # colour phases x_a x_b (x_a = roots(l, lbar), quarks carry Phi = l).
    y = [1.0 / complex(v) for v in point['fugacities']]
    total = 0.0 + 0.0j
    per_q = {}
    term_re = {}
    term_im = {}


    diquark_point = point.copy()
    diquark_point.pop("l", None)
    diquark_point.pop("lbar", None)
    #diquark_point.pop("polyakov", None)

    calc = TorchDiquarkDiscontinuityCalculator_schemeI(
        device=device, N_p=N_p, N_k=N_k,
        dz_deposit=dz_deposit,
        include_diag=False,
        include_mixed=True,
        **diquark_point
    )

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T],
        n_gl, device, calc.dtype
    )

    q_chunk = 512
    pairs_to_run = ["12"] if point.get("polyakov", True) is False else PAIRS

    with torch.inference_mode():
        for pair in pairs_to_run:
            I_q_parts = []
            I_q_re_parts = []
            I_q_im_parts = []

            for start in range(0, len(q), q_chunk):
                q_part = q[start:start + q_chunk]
                z = calc.z_deposit

                disc = calc.disc_diquark(z, q_part, pair=pair)
                if isinstance(disc, tuple):
                    disc = disc[-1]

                disc = torch.where(
                    disc.abs() > 1e3,
                    torch.zeros_like(disc),
                    disc
                )

                y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]

                w = bose_weight(
                    z, T, y_prod, device, calc.complex_dtype
                )

                w = torch.where(
                    z.abs()[None, :] <= 6500.0,
                    w[None, :],
                    torch.zeros_like(w)[None, :]
                )

                # The two separate terms:
                #
                #   Re(n_b) Re(Disc)
                #   - Im(n_b) Im(Disc)
                #
                integrand_re = w.real * disc.real
                integrand_im = -w.imag * disc.imag

                I_q_re_parts.append(
                    torch.trapezoid(
                        integrand_re,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

                I_q_im_parts.append(
                    torch.trapezoid(
                        integrand_im,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

                # Original complex result, retained for terms=False
                I_q_parts.append(
                    torch.trapezoid(
                        disc * w,
                        dx=calc.dz,
                        dim=1
                    ) * q_part**2
                )

            I_q_re = torch.cat(I_q_re_parts)
            I_q_im = torch.cat(I_q_im_parts)

            if terms:
                # Integrate over q separately   
                V_re = (
                    I_q_re * w_q
                ).sum() / (4 * np.pi**3)

                V_im = (
                    I_q_im * w_q
                ).sum() / (4 * np.pi**3)

                term_re[pair] = V_re.item()
                term_im[pair] = V_im.item()

            else:
                I_q = torch.cat(I_q_parts)

                V = (
                    I_q * w_q.to(calc.complex_dtype)
                ).sum() / (4 * np.pi**3)

                total += complex(V)

                if return_per_q:
                    per_q[pair] = I_q.cpu().numpy()

    if terms:
        if anti_distinct:
            term_re = {k: 2.0 * v for k, v in term_re.items()}
            term_im = {k: 2.0 * v for k, v in term_im.items()}

        if not point.get("polyakov", True):
            term_re = {k: 3.0 * v for k, v in term_re.items()}
            term_im = {k: 3.0 * v for k, v in term_im.items()}

        # Include the final 1/2 factor from the original function
        term_re = {k: v for k, v in term_re.items()}
        term_im = {k: v for k, v in term_im.items()}

        return {
            "Re_nb_Re_Disc": term_re,
            "-Im_nb_Im_Disc": term_im,
            "total": {
                k: term_re[k] + term_im[k]
                for k in term_re
            }
        }

    if anti_distinct:
        total = 2.0 * total
        per_q = {k: 2.0 * v for k, v in per_q.items()}

    if not point.get("polyakov", True):
        total = 3.0 * total
        per_q = {k: 3.0 * v for k, v in per_q.items()}

    if return_per_q:
        return total, q.cpu().numpy(), per_q

    return total





def Pion_pressure_NonThermal_schemeI(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False):

    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    debug_Iq = False

    T = point['T']
    total = 0.0
    per_q = {}

    pion_point = point.copy()
    pion_point.pop("fugacities", None)

    polyakov = point.get("polyakov", True)

    calc = TorchPionCalculator_schemeI(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit,
                                include_diag=True, include_mixed=True,
                                **pion_point)

    
    if point['a_S'] == 0:
        q_cutoff = point['Lambda']
    else:
        q_cutoff = 8000 + 20*T
    q_panels = [0.0]

    if q_cutoff > 750.0:
        q_panels.append(750.0)

    if q_cutoff > 1500.0:
        q_panels.append(1500.0)

    if q_cutoff > 3000.0:
        q_panels.append(3000.0)

    q_panels.append(q_cutoff)

    q_panels = sorted(set(q_panels))

    q, w_q = gauss_legendre_panels(
        q_panels, n_gl, device, calc.dtype
    )

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 8000 + 20*T], n_gl, device, calc.dtype)


    # Debug storage[::-1]
    if debug_Iq:
        Iq_debug = {}

    q_chunk = 512  # bound peak memory of the (N_q, N_p, N_k) kinematics tensors

    I_q_parts = []

    for start in range(0, len(q), q_chunk):
        q_part = q[start:start + q_chunk]
        z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy())
        # guard |phi| > 1e3 as in the reference z-integrand (never fires)

        # Guard |delta| > 1e3
        delta = torch.where(
            delta.abs() > 1e3,
            torch.zeros_like(delta),
            delta
        )

        # Restrict the z integration window
        z_mask = (z >= -6000.0) & (z <= 0.0)

        delta_window = torch.where(
            z_mask[None, :],
            delta,
            torch.zeros_like(delta)
        )

        # I(q) = q^2 * int dz |delta(z,q)|
        I_q_parts.append(
            torch.trapezoid(
                delta_window,
                dx=calc.dz,
                dim=1
            )
            * q_part.square().to(calc.dtype)
        )
        
    I_q = torch.cat(I_q_parts)  

        
    # Save I(q) for this pair only when debugging
    if debug_Iq:
        Iq_debug = I_q.detach().cpu().numpy()
        q_debug = q.detach().cpu().numpy()

        filename = f"debug_Iq_T{T:.1f}.npz"

        np.savez(
            filename,
            q=q_debug,
            I_q=Iq_debug,
            T=T
        )

        print(
            f"Saved I(q): {filename} "
            f"(N_q={len(q_debug)})",
            flush=True
        )


                                        # (N_q,)
    V = 3*(I_q * w_q).sum() / (4 * np.pi**3)
    total += complex(V)
    if return_per_q:
        per_q = I_q.cpu().numpy()



    if return_per_q:
        return total, q.cpu().numpy(), per_q
    return total






def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Vacuum-subtracted (non-thermal) pion integral vs temperature, mu = 0.\n\n"
            "For every T: solve the non-local (P)NJL gap equations at (T, mu=0)\n"
            "(warm-started from the previous T, so the order of --T matters),\n"
            "then evaluate Pion_pressure_NonThermal_schemeI:\n"
            "  P_pi(T) = 3/(4 pi^3) int dq q^2 int_{-6000}^{0} dz delta_pi(z, q)\n"
            "with the scheme-1 pion phase shift INCLUDING the Landau-damping\n"
            "terms, NO Bose factor, q up to 8000 + 20 T MeV. The vacuum value\n"
            "P_pi(0) is taken at T = 1 MeV, mu = 0 and subtracted.\n"
            "Only gv and aS/aV/aD are free model inputs; Gd = 1 x Gs, mu = 0.\n\n"
            "Outputs:\n"
            "  <out>.csv  columns T,l,sigma,P_pion,P_pion_subtracted,\n"
            "             P_pion_subtracted_over_T4   (MeV, MeV^4, dimensionless)\n"
            "  <out>.png  P_pi(T) and (P_pi(T) - P_pi(0))/T^4 (only with --save-plot)\n"
            "  (debug_Iq_T<T>.npz dumps of I(q) are off; set debug_Iq = True in\n"
            "             Pion_pressure_NonThermal_schemeI to re-enable them.)\n\n"
            "The pressure functions used by the production scripts\n"
            "(Pion/Sigma/PionSigma/diquark_pressure) are library functions; run\n"
            "them via Fluc-Pressure.py."),
        epilog=(
            "examples:\n"
            "  python torch_thermo_diquark.py                         # 15 T in [1, 500] MeV, PNJL\n"
            "  python torch_thermo_diquark.py --T 50 100 150 200 --no-polyakov\n"
            "  python torch_thermo_diquark.py --aS 6 --aV 6 --aD 6 --N_p 584 --N_k 90 --dz 0.5\n"
            "  python torch_thermo_diquark.py --device cpu --out /tmp/pion_test"))

    g_model = ap.add_argument_group("model / scan")
    g_model.add_argument("--T", type=float, nargs="+", metavar="T",
                         default=list(np.linspace(1.0, 500.0, 15)),
                         help="temperatures in MeV, processed in the given order "
                              "(each gap solve is warm-started from the previous "
                              "one). Default: 15 points linspace(1, 500)")
    g_model.add_argument("--gv", type=float, default=1e-4,
                         help="vector coupling ratio Gv/Gs used by the gap "
                              "solver. Default: %(default)g")
    g_model.add_argument("--aS", type=int, default=5,
                         help="scalar form-factor mode; ALSO selects the "
                              "parameter state (Lambda, Gs, m0). Valid: 0, 2, 3, "
                              "4, 5, 6 (0 = local NJL, 2-5 = Lorentzian-type, "
                              "6 = Gaussian). Default: %(default)s")
    g_model.add_argument("--aV", type=int, default=5,
                         help="vector form-factor mode (0-6). Default: %(default)s")
    g_model.add_argument("--aD", type=int, default=5,
                         help="diquark form-factor mode (0-6; enters the gap "
                              "solver only, the pion vertex uses aS). "
                              "Default: %(default)s")
    g_model.add_argument("--polyakov",
                         action=argparse.BooleanOptionalAction,
                         default=True,
                         help="PNJL (Polyakov loop solved with the gap "
                              "equations); --no-polyakov = NJL with l = lbar = 1. "
                              "Default: PNJL")

    g_num = ap.add_argument_group("numerics")
    g_num.add_argument("--N_p", type=int, default=384,
                       help="Gauss-Legendre nodes in the loop momentum |p| "
                            "(production: 584). Default: %(default)s")
    g_num.add_argument("--N_k", type=int, default=64,
                       help="Gauss-Legendre nodes in cos(theta) "
                            "(production: 90). Default: %(default)s")
    g_num.add_argument("--dz", type=float, default=1.0, metavar="MEV",
                       help="bin width of the uniform energy (z) deposit grid "
                            "in MeV (production: 0.5). Default: %(default)s")
    g_num.add_argument("--n_gl", type=int, default=64,
                       help="Gauss-Legendre nodes PER q-panel (panels "
                            "0/750/1500/3000/8000+20T MeV). Default: %(default)s")
    g_num.add_argument("--device", default="cuda",
                       help="torch device: cuda, mps (float32) or cpu. "
                            "Default: %(default)s")

    g_out = ap.add_argument_group("output")
    g_out.add_argument("--out",
                       default=os.path.join(HERE, "torch_pion_pressure"),
                       metavar="PATH",
                       help="output path WITHOUT extension; writes PATH.csv "
                            "(and PATH.png with --save-plot). "
                            "Default: <scripts>/torch_pion_pressure")
    g_out.add_argument("--save-plot", action="store_true",
                       help="also write the two-panel pion-pressure plot "
                            "to PATH.png (off by default)")

    args = ap.parse_args()

    rows = []
    warm0 = None

    # -------------------------------------------------
    # Calculate vacuum pressure P(T=0)
    # -------------------------------------------------

    point_vac, warm_vac = solve_point(
        1, 0.0,
        args.aS, args.aV, args.aD,
        gv=args.gv,
        warm_start=None,
        polyakov=args.polyakov
    )

    P_pi_vac = Pion_pressure_NonThermal_schemeI(
        point_vac,
        device=args.device,
        N_p=args.N_p,
        N_k=args.N_k,
        n_gl=args.n_gl,
        dz_deposit=args.dz
    ).real

    print(f"Vacuum pion pressure P_pi(0) = {P_pi_vac:+.6e}",
          flush=True)

    # -------------------------------------------------
    # Temperature loop
    # -------------------------------------------------

    for T in args.T:

        t0 = time.perf_counter()

        point0, warm0 = solve_point(
            T, 0.0,
            args.aS, args.aV, args.aD,
            gv=args.gv,
            warm_start=warm0,
            polyakov=args.polyakov
        )

        P_pi = Pion_pressure_NonThermal_schemeI(
            point0,
            device=args.device,
            N_p=args.N_p,
            N_k=args.N_k,
            n_gl=args.n_gl,
            dz_deposit=args.dz
        ).real

        # Vacuum-subtracted pressure
        P_pi_sub = P_pi - P_pi_vac

        l = warm0[0]

        rows.append((
            T,
            l,
            point0["sigma"],
            P_pi,
            P_pi_sub,
            P_pi_sub / T**4
        ))

        print(
            f"T={T:5.1f}  "
            f"l={l:.4f}  "
            f"sigma={point0['sigma']:8.3f}  "
            f"P_pi={P_pi:+.6e}  "
            f"P_pi_sub={P_pi_sub:+.6e}  "
            f"P_pi_sub/T4={P_pi_sub/T**4:+.6e}  "
            f"[{time.perf_counter()-t0:.1f}s]",
            flush=True
        )

    # -------------------------------------------------
    # Save CSV
    # -------------------------------------------------

    arr = np.array(rows)

    np.savetxt(
        args.out + ".csv",
        arr,
        delimiter=",",
        header="T,l,sigma,P_pion,P_pion_subtracted,P_pion_subtracted_over_T4",
        comments=""
    )

    print(f"# wrote {args.out}.csv")

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------

    if not args.save_plot:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Raw pressure
    axes[0].plot(
        arr[:, 0],
        arr[:, 3],
        "o-",
        label="pions"
    )

    axes[0].set_xlabel("T [MeV]")
    axes[0].set_ylabel(r"$P_\pi$ [MeV$^4$]")
    axes[0].set_title("Pion pressure")
    axes[0].legend()

    # Vacuum-subtracted pressure divided by T^4
    axes[1].plot(
        arr[:, 0],
        arr[:, 5],
        "o-",
        label=r"$(P_\pi(T)-P_\pi(0))/T^4$"
    )

    axes[1].set_xlabel("T [MeV]")
    axes[1].set_ylabel(r"$(P_\pi(T)-P_\pi(0))/T^4$")
    axes[1].set_title("Vacuum-subtracted pion pressure")
    axes[1].legend()

    for ax in axes:
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)

    model = "PNJL" if args.polyakov else "NJL"

    fig.suptitle(rf"Non-local {model}: pion thermodynamics")

    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)

    print(f"# wrote {args.out}.png")


if __name__ == "__main__":
    main()



