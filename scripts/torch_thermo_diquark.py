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

import nonlocal_phaseshift as nl  # gap solver + roots (SU2Diquark not needed)
from TorchDeltaCalculator import TorchPionCalculator, TorchSigmaCalculator, TorchDeltaCalculator,TorchDiquarkCalculator_NJL,TorchDiquarkDiscontinuityCalculator, TorchDeltaExactCalculator, gauss_legendre_panels
from TorchDeltaCalculator_SchemeII import TorchPionCalculator_SchemeII, TorchSigmaCalculator_SchemeII, TorchDiquarkCalculator_NJL_SchemeII, TorchDiquarkDiscontinuityCalculator_SchemeII

PAIRS = ["12", "13", "23"]
MAX_MU_STEP_OVER_T = 0.1   # max |Δmu|/T per continuation step


# def solve_point(T, mu, state="5", gv=1e-4, gd=1.0, T0=270.0, warm_start=None):
#     """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""
#     nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[state]
#     nl.Gv = gv * nl.Gs
#     nl.Gd = gd * nl.Gs
#     x = np.asarray(nl.Pot_Sol(T, mu, T0, warm_start=warm_start), dtype=float)
#     l, lbar, sigma, omega = x
#     y = [complex(v) for v in nl.roots(l, lbar)]
#     return dict(sigma=sigma, omega=omega, fugacities=y,
#                 Lambda=nl.Lamba_CutOff, Gs=nl.Gs, m0=nl.m0,
#                 T=T, mu=mu, Gd=nl.Gd), x


# def solve_point_continuation(T, mu, state="5", gv=1e-4, gd=1.0, T0=270.0,
#                              warm_start=None, warm_mu=0.0):
#     """Solve at ``mu`` using short, validated chemical-potential steps.

#     If ``warm_start`` is None, first obtain a converged solution at mu=0 via
#     cold start to establish the initial warm state.
#     """
#     if warm_start is None:
#         # Anchor at mu=0 with cold start, then walk to mu
#         anchor_pt, anchor_state = solve_point(T, 0.0, state=state, gv=gv,
#                                               gd=gd, T0=T0, warm_start=None)
#         if mu == 0.0:
#             return anchor_pt, anchor_state
#         state_out = anchor_state
#         start_mu = 0.0
#     else:
#         state_out = warm_start
#         start_mu = float(warm_mu)

#     if mu == start_mu:
#         point, state_out = solve_point(T, mu, state=state, gv=gv, gd=gd, T0=T0,
#                                        warm_start=state_out)
#         return point, state_out

#     distance = abs(mu - start_mu)
#     n_steps = max(1, int(np.ceil(distance / (MAX_MU_STEP_OVER_T * T))))
#     point = None
#     for step_mu in np.linspace(start_mu, mu, n_steps + 1)[1:]:
#         point, state_out = solve_point(
#             T, step_mu, state=state, gv=gv, gd=gd, T0=T0,
#             warm_start=state_out,
#         )
#     return point, state_out




def solve_point(T, mu, aS=5,aV=5,aD=5 , gv=1e-4, gd=1.0,
                T0=270.0, warm_start=None, polyakov=True):
    """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""

    # aS determines the parameter-state
    state = str(int(round(float(aS))))

    if state not in nl.variable_map:
        raise ValueError(
            f"Invalid aS={aS}. Available states: "
            f"{sorted(nl.variable_map.keys())}"
        )

    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[state]
    nl.Gv = gv * nl.Gs
    nl.Gd = gd * nl.Gs


    if polyakov:
        # PNJL
        x = np.asarray(
            nl.Pot_Sol(T, mu, T0, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    else:
        # NJL: append fixed Polyakov values
        # Pot_Sol_NJL returns [sigma, omega]
        x = np.asarray(
            nl.Pot_Sol_NJL(T, mu,a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    if len(x) == 2:
        sigma, omega = x
        x = np.array([1.0, 1.0, sigma, omega])


    l, lbar, sigma, omega = x

    y = [complex(v) for v in nl.roots(l, lbar)]

    return dict(
        sigma=sigma,
        omega=omega,
        l=l,
        lbar=lbar,
        fugacities=y,
        Lambda=nl.Lamba_CutOff,
        Gs=nl.Gs,
        m0=nl.m0,
        T=T,
        mu=mu,
        Gd=nl.Gd,
        a_S=aS,
        a_V=aV,
        a_D=aD,
        polyakov=polyakov
    ), x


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






# def bose_weight(z, T, y_prod, device, cdtype):
#     """sgn(z) / (exp(|z|/T) * y1*y2 - 1), complex (as in the C++ z-integrands)."""
#     y = torch.tensor(y_prod, device=device, dtype=cdtype)
#     ex = torch.exp(torch.clamp(z.abs() / T, max=60.0)).to(cdtype)
#     w = torch.sign(z).to(cdtype) / (ex * y - 1.0)
#     # guards from z_integrand_Real/Imag
#     w = torch.where(torch.isfinite(w.real) & torch.isfinite(w.imag),
#                     w, torch.zeros_like(w))
#     w = torch.where(w.abs() > 1e10, torch.zeros_like(w), w)
#     return w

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








def Pion_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False, Landau=False):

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
                                dz_deposit=dz_deposit,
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

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T], n_gl, device, calc.dtype)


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
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False, Landau=False):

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

    polyakov = point.get("polyakov", True)

    pion_point = point.copy()
    pion_point.pop("fugacities", None)

    calc = TorchSigmaCalculator(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit,
                                include_diag = Landau, include_mixed=True,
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

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T], n_gl, device, calc.dtype)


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






def diquark_pressure(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False,
                     anti_distinct=True, Landau=False):

    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz delta * Re(bose).

    delta is evaluated on the calculator's uniform 1-MeV deposit grid with
    the FFT Kramers-Kronig (phase_shift_deposit_grid) — no sparse-grid KK or
    interpolation loss — and the z-integral is a trapezoid on that grid,
    restricted to |z| <= 6500 (the reference window). The q-integral uses a
    composite Gauss-Legendre rule (n_gl nodes per panel); I(q) is smooth.
    """
    debug_Iq = False

    T = point['T']
    y = point['fugacities']
    total = 0.0 + 0.0j
    per_q = {}

    polyakov = point.get("polyakov", True)

    diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    calc_class = TorchDiquarkCalculator_NJL if not polyakov else TorchDiquarkDiscontinuityCalculator

    calc = calc_class(device=device, N_p=N_p, N_k=N_k,
                      dz_deposit=dz_deposit,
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

    q_chunk = 512
    pairs_to_run = ["12"] if not polyakov else PAIRS

    with torch.inference_mode():
        for pair in pairs_to_run:
            I_q_parts = []
            for start in range(0, len(q), q_chunk):
                q_part = q[start:start + q_chunk]

                if polyakov:
                    z, delta = calc.disc_diquark_deposit_grid(q_part.cpu().numpy(), pair=pair)
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]
                    w = bose_weight(z, T, y_prod, device, calc.complex_dtype)
                    w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                                    torch.zeros_like(w)[None, :])
                    integrand = delta.to(calc.complex_dtype) * w
                    I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                                     * (q_part**2).to(calc.complex_dtype))
                else:
                    z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy())
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    w = bose_weight_normal(z, T)
                    w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                                    torch.zeros_like(w)[None, :])
                    integrand = delta * w
                    I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                                     * q_part**2)

            I_q = torch.cat(I_q_parts)

            if debug_Iq:
                Iq_debug[pair] = I_q.detach().cpu().numpy()

            if polyakov:
                V = (I_q * w_q.to(calc.complex_dtype)).sum() / (4 * np.pi**3)
                total += complex(V)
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
    y = point['fugacities']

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
    y = point['fugacities']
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

























def Pion_pressure_SchemeII(point, device='mps', q_max=10000.0, n_gl=64,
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

    calc = TorchPionCalculator_SchemeII(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit,
                                include_diag=True, include_mixed=True,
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

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T], n_gl, device, calc.dtype)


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












def Sigma_pressure_SchemeII(point, device='mps', q_max=10000.0, n_gl=64,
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

    calc = TorchSigmaCalculator_SchemeII(device=device, N_p=N_p, N_k=N_k,
                                dz_deposit=dz_deposit,
                                include_diag=False, include_mixed=True,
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

    q, w_q = gauss_legendre_panels(
        [0.0, 750.0, 1500.0, 3000.0, 4000 + 20*T], n_gl, device, calc.dtype)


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





def diquark_pressure_SchemeII(point, device='mps', q_max=10000.0, n_gl=64,
                     N_p=384, N_k=64, dz_deposit=1.0, return_per_q=False,
                     anti_distinct=True):
    debug_Iq = False

    T = point['T']
    y = point['fugacities']
    total = 0.0 + 0.0j
    per_q = {}

    polyakov = point.get("polyakov", True)

    diquark_point = point.copy()
    # diquark_point.pop("l", None)
    # diquark_point.pop("lbar", None)

    calc_class = TorchDiquarkCalculator_NJL_SchemeII if not polyakov else TorchDiquarkDiscontinuityCalculator_SchemeII

    calc = calc_class(device=device, N_p=N_p, N_k=N_k,
                      dz_deposit=dz_deposit,
                      include_diag=False, include_mixed=True, **diquark_point)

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

    q_chunk = 512
    pairs_to_run = ["12"] if not polyakov else PAIRS

    with torch.inference_mode():
        for pair in pairs_to_run:
            I_q_parts = []
            for start in range(0, len(q), q_chunk):
                q_part = q[start:start + q_chunk]

                if polyakov:
                    z, delta = calc.disc_diquark_deposit_grid(q_part.cpu().numpy(), pair=pair)
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    y_prod = y[int(pair[0]) - 1] * y[int(pair[1]) - 1]
                    w = bose_weight(z, T, y_prod, device, calc.complex_dtype)
                    w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                                    torch.zeros_like(w)[None, :])
                    integrand = delta.to(calc.complex_dtype) * w
                    I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                                     * (q_part**2).to(calc.complex_dtype))
                else:
                    z, delta = calc.phase_shift_deposit_grid(q_part.cpu().numpy())
                    delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
                    w = bose_weight_normal(z, T)
                    w = torch.where(z.abs()[None, :] <= 6500.0, w[None, :],
                                    torch.zeros_like(w)[None, :])
                    integrand = delta * w
                    I_q_parts.append(torch.trapezoid(integrand, dx=calc.dz, dim=1)
                                     * q_part**2)

            I_q = torch.cat(I_q_parts)

            if debug_Iq:
                Iq_debug[pair] = I_q.detach().cpu().numpy()

            if polyakov:
                V = (I_q * w_q.to(calc.complex_dtype)).sum() / (4 * np.pi**3)
                total += complex(V)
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




def diquarkExact_pressure_SchemeII(
    point, device='mps', q_max=10000.0, n_gl=64, N_p=384, N_k=64,
    dz_deposit=1.0, return_per_q=False, anti_distinct=True, terms=False
):
    """P_diq = Re sum_pairs 1/(4 pi^3) int dq q^2 int dz Disc * bose."""
    debug_Iq = False
    T = point['T']
    y = point['fugacities']
    total = 0.0 + 0.0j
    per_q = {}
    term_re = {}
    term_im = {}


    diquark_point = point.copy()
    diquark_point.pop("l", None)
    diquark_point.pop("lbar", None)
    #diquark_point.pop("polyakov", None)

    calc = TorchDiquarkDiscontinuityCalculator_SchemeII(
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




import inspect
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--Boson", choices=["pion", "diquark", "diquark_exact"], default="diquark", help="Choose bosonic channel: pion or diquark")
    ap.add_argument("--T", type=float, nargs="+", default=list(np.linspace(2.0, 500.0, 15)))
    ap.add_argument("--dmu", type=float, default=20.0)
    ap.add_argument("--gv", type=float, default=1e-4)
    ap.add_argument("--aS", type=int, default=5, help="Scalar form-factor mode")
    ap.add_argument("--aV", type=int, default=5, help="Vector form-factor mode")
    ap.add_argument("--aD", type=int, default=5, help="Diquark form-factor mode")
    ap.add_argument("--N_p", type=int, default=384)
    ap.add_argument("--dz", type=float, default=1.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--polyakov", action=argparse.BooleanOptionalAction, default=True, help="Use PNJL Polyakov loop. Disable for NJL (l=lbar=1).")
    ap.add_argument("--terms", action=argparse.BooleanOptionalAction, default=False, help="Separate pressure contributions when supported.")
    ap.add_argument("--out", default=os.path.join(HERE, "torch_diquark_thermo"))

    args = ap.parse_args()

    if args.validate:
        validate(args.device)
        return

    rows = []
    term_rows = []
    warm0 = warm1 = None

    boson_pressure_func = diquarkExact_pressure
    has_terms = "terms" in inspect.signature(boson_pressure_func).parameters
    use_terms = args.terms and has_terms

    T_ref = 10.0
    point_ref, warm_ref = solve_point(T_ref, 0.0, args.aS, args.aV, args.aD, gv=args.gv, warm_start=None, polyakov=args.polyakov)

    if args.polyakov:
        V_ref = nl.Potential_PNJL(warm_ref, T_ref, 0.0, 270)
    else:
        V_ref = nl.Potential_NJL(warm_ref[2:], T_ref, 0.0)

    for T in args.T:
        t0 = time.perf_counter()

        point0, warm0 = solve_point(T, 0.0, args.aS, args.aV, args.aD, gv=args.gv, warm_start=warm0, polyakov=args.polyakov)
        sol0 = warm0

        if args.polyakov:
            V_q0 = nl.Potential_PNJL(sol0, T, 0.0, 270)
        else:
            V_q0 = nl.Potential_NJL(sol0[2:], T, 0.0)

        P_q0 = -V_q0 + V_ref

        if use_terms:
            terms0 = boson_pressure_func(point0, device=args.device, N_p=args.N_p, dz_deposit=args.dz, terms=True)
            P_d0 = sum(terms0["total"].values()).real
        else:
            P_d0 = boson_pressure_func(point0, device=args.device, N_p=args.N_p, dz_deposit=args.dz).real

        point1, warm1 = solve_point(T, args.dmu, args.aS, args.aV, args.aD, gv=args.gv, warm_start=warm1, polyakov=args.polyakov)
        sol1 = warm1

        if args.polyakov:
            V_q1 = nl.Potential_PNJL(sol1, T, args.dmu, 270)
        else:
            V_q1 = nl.Potential_NJL(sol1[2:], T, args.dmu)

        P_q1 = -V_q1 + V_ref

        if use_terms:
            terms1 = boson_pressure_func(point1, device=args.device, N_p=args.N_p, dz_deposit=args.dz, terms=True)
            P_d1 = sum(terms1["total"].values()).real
        else:
            P_d1 = boson_pressure_func(point1, device=args.device, N_p=args.N_p, dz_deposit=args.dz).real

        P0 = P_q0 + P_d0
        P1 = P_q1 + P_d1

        chi2_q = 2.0 * (P_q1 - P_q0) / args.dmu**2 / T**2
        chi2_d = 2.0 * (P_d1 - P_d0) / args.dmu**2 / T**2
        chi2 = chi2_q + chi2_d

        if use_terms:
            term_rows.append((T, sum(terms0["Re_nb_Re_Disc"].values()).real, sum(terms0["-Im_nb_Im_Disc"].values()).real, sum(terms0["total"].values()).real, sum(terms1["Re_nb_Re_Disc"].values()).real, sum(terms1["-Im_nb_Im_Disc"].values()).real, sum(terms1["total"].values()).real))

        l = warm0[0]

        rows.append((T, l, point0["sigma"], P_q0, P_d0, P0, P_q0 / T**4, P_d0 / T**4, P0 / T**4, chi2_q, chi2_d, chi2))

        if use_terms:
            print(f"T={T:5.1f}  l={l:.4f}  sigma={point0['sigma']:8.3f}  Pq={P_q0:+.6e}  Pd={P_d0:+.6e}  angle={term_rows[-1][1]:+.6e}  magnitude={term_rows[-1][2]:+.6e}  angle+magnitude={term_rows[-1][3]:+.6e}  total={P0:+.6e}  chi2_q={chi2_q:+.6e}  chi2_d={chi2_d:+.6e}  chi2={chi2:+.6e}  [{time.perf_counter() - t0:.1f}s]", flush=True)
        else:
            print(f"T={T:5.1f}  l={l:.4f}  sigma={point0['sigma']:8.3f}  Pq={P_q0:+.6e}  Pd={P_d0:+.6e}  P={P0:+.6e}  chi2_q={chi2_q:+.6e}  chi2_d={chi2_d:+.6e}  chi2={chi2:+.6e}  [{time.perf_counter() - t0:.1f}s]", flush=True)

    arr = np.array(rows)

    np.savetxt(args.out + ".csv", arr, delimiter=",", header="T,l,sigma,P_q,P_diq,P_total,P_q_over_T4,P_diq_over_T4,P_total_over_T4,chi2_q,chi2_diq,chi2_total", comments="")
    print(f"# wrote {args.out}.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(arr[:, 0], arr[:, 6], "o-", label="quarks")

    if use_terms:
        terms = np.array(term_rows)
        axes[0].plot(terms[:, 0], terms[:, 1] / terms[:, 0]**4, "s:", label="angle")
        axes[0].plot(terms[:, 0], terms[:, 2] / terms[:, 0]**4, "^-.", label="magnitude")
        axes[0].plot(terms[:, 0], terms[:, 3] / terms[:, 0]**4, "d-", label="angle+magnitude")
        axes[0].plot(terms[:, 0], (arr[:, 3] + terms[:, 3]) / terms[:, 0]**4, "k--", label="total")
    else:
        axes[0].plot(arr[:, 0], arr[:, 7], "s-", label="diquarks")
        axes[0].plot(arr[:, 0], arr[:, 8], "k--", label="sum")

    axes[0].set_xlabel("T [MeV]")
    axes[0].set_ylabel(r"$P/T^4$")
    axes[0].legend()

    axes[1].plot(arr[:, 0], arr[:, 9], "o-", label="quarks")

    if use_terms:
        terms = np.array(term_rows)
        chi2_angle = 2.0 * (terms[:, 4] - terms[:, 1]) / args.dmu**2 / terms[:, 0]**2
        chi2_magnitude = 2.0 * (terms[:, 5] - terms[:, 2]) / args.dmu**2 / terms[:, 0]**2
        chi2_angle_magnitude = 2.0 * (terms[:, 6] - terms[:, 3]) / args.dmu**2 / terms[:, 0]**2
        axes[1].plot(terms[:, 0], chi2_angle, "s:", label="angle")
        axes[1].plot(terms[:, 0], chi2_magnitude, "^-.", label="magnitude")
        axes[1].plot(terms[:, 0], chi2_angle_magnitude, "d-", label="angle+magnitude")
        axes[1].plot(terms[:, 0], arr[:, 11], "k--", label="total")
    else:
        axes[1].plot(arr[:, 0], arr[:, 10], "s-", label="diquarks")
        axes[1].plot(arr[:, 0], arr[:, 11], "k--", label="sum")

    axes[1].set_xlabel("T [MeV]")
    axes[1].set_ylabel(r"$\chi_2=T^{-2}\,\partial^2P/\partial\mu^2$")
    axes[1].legend()

    for ax in axes:
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)

    model = "PNJL" if args.polyakov else "NJL"
    fig.suptitle(rf"Non-local {model} + diquark thermodynamics")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)

    print(f"# wrote {args.out}.png")


if __name__ == "__main__":
    main()



# import argparse
# import inspect
# import os
# import time

# import numpy as np


# def main():
#     ap = argparse.ArgumentParser()

#     ap.add_argument("--validate", action="store_true")

#     ap.add_argument(
#         "--Boson",
#         choices=["pion", "diquark", "diquark_exact"],
#         default="diquark_exact",
#         help="Choose bosonic channel: pion, diquark, or diquark_exact",
#     )

#     ap.add_argument(
#         "--T",
#         type=float,
#         nargs="+",
#         default=list(np.linspace(50.0, 500.0, 25)),
#     )

#     ap.add_argument("--dmu", type=float, default=20.0)
#     ap.add_argument("--gv", type=float, default=1e-4)

#     ap.add_argument("--aS", type=int, default=5)
#     ap.add_argument("--aV", type=int, default=5)
#     ap.add_argument("--aD", type=int, default=5)

#     ap.add_argument("--N_p", type=int, default=384)
#     ap.add_argument("--dz", type=float, default=1.5)

#     ap.add_argument("--device", default="cuda")

#     ap.add_argument(
#         "--polyakov",
#         action=argparse.BooleanOptionalAction,
#         default=True,
#         help="Use PNJL Polyakov loop. Disable for NJL (l=lbar=1).",
#     )

#     ap.add_argument(
#         "--terms",
#         action=argparse.BooleanOptionalAction,
#         default=False,
#         help="Separate pressure contributions when supported.",
#     )

#     ap.add_argument(
#         "--out",
#         default=os.path.join(HERE, "torch_diquark_thermo"),
#     )

#     args = ap.parse_args()

#     # ============================================================
#     # Validation
#     # ============================================================

#     if args.validate:
#         validate(args.device)
#         return

#     # ============================================================
#     # Select bosonic pressure function
#     # ============================================================

#     boson_functions = {
#         "pion": Pion_pressure,
#         "diquark": diquark_pressure,
#         "diquark_exact": diquarkExact_pressure,
#     }

#     boson_pressure_func = boson_functions[args.Boson]

#     has_terms = (
#         "terms" in inspect.signature(boson_pressure_func).parameters
#     )

#     use_terms = args.terms and has_terms

#     if args.terms and not has_terms:
#         print(
#             f"Warning: {args.Boson} does not support terms=True. "
#             "Using the total bosonic pressure instead.",
#             flush=True,
#         )

#     # ============================================================
#     # Storage
#     # ============================================================

#     rows = []
#     term_rows = []

#     warm0 = None
#     warm1 = None

#     # ============================================================
#     # Reference pressure
#     # ============================================================

#     T_ref = 10.0

#     point_ref, warm_ref = solve_point(
#         T_ref,
#         0.0,
#         args.aS,
#         args.aV,
#         args.aD,
#         gv=args.gv,
#         warm_start=None,
#         polyakov=args.polyakov,
#     )

#     if args.polyakov:
#         V_ref = nl.Potential_PNJL(
#             warm_ref,
#             T_ref,
#             0.0,
#             270,
#         )
#     else:
#         V_ref = nl.Potential_NJL(
#             warm_ref[2:],
#             T_ref,
#             0.0,
#         )

#     # ============================================================
#     # Main temperature loop
#     # ============================================================

#     for T in args.T:

#         t0 = time.perf_counter()

#         # --------------------------------------------------------
#         # Solve at mu = 0
#         # --------------------------------------------------------

#         point0, warm0 = solve_point(
#             T,
#             0.0,
#             args.aS,
#             args.aV,
#             args.aD,
#             gv=args.gv,
#             warm_start=warm0,
#             polyakov=args.polyakov,
#         )

#         sol0 = warm0

#         if args.polyakov:
#             V_q0 = nl.Potential_PNJL(
#                 sol0,
#                 T,
#                 0.0,
#                 270,
#             )
#         else:
#             V_q0 = nl.Potential_NJL(
#                 sol0[2:],
#                 T,
#                 0.0,
#             )

#         P_q0 = -V_q0 + V_ref

#         # --------------------------------------------------------
#         # Bosonic pressure at mu = 0
#         # --------------------------------------------------------

#         if use_terms:

#             terms0 = boson_pressure_func(
#                 point0,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#                 terms=True,
#             )

#             P_re0 = sum(
#                 terms0["Re_nb_Re_Disc"].values()
#             ).real

#             P_im0 = sum(
#                 terms0["-Im_nb_Im_Disc"].values()
#             ).real

#             P_d0 = sum(
#                 terms0["total"].values()
#             ).real

#         else:

#             P_d0 = boson_pressure_func(
#                 point0,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#             ).real

#         # --------------------------------------------------------
#         # Solve at mu = dmu
#         # --------------------------------------------------------

#         point1, warm1 = solve_point(
#             T,
#             args.dmu,
#             args.aS,
#             args.aV,
#             args.aD,
#             gv=args.gv,
#             warm_start=warm1,
#             polyakov=args.polyakov,
#         )

#         sol1 = warm1

#         if args.polyakov:
#             V_q1 = nl.Potential_PNJL(
#                 sol1,
#                 T,
#                 args.dmu,
#                 270,
#             )
#         else:
#             V_q1 = nl.Potential_NJL(
#                 sol1[2:],
#                 T,
#                 args.dmu,
#             )

#         P_q1 = -V_q1 + V_ref

#         # --------------------------------------------------------
#         # Bosonic pressure at mu = dmu
#         #
#         # Needed to calculate chi_2 for each contribution.
#         # These values are not saved as pressure columns.
#         # --------------------------------------------------------

#         if use_terms:

#             terms1 = boson_pressure_func(
#                 point1,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#                 terms=True,
#             )

#             P_re1 = sum(
#                 terms1["Re_nb_Re_Disc"].values()
#             ).real

#             P_im1 = sum(
#                 terms1["-Im_nb_Im_Disc"].values()
#             ).real

#             P_d1 = sum(
#                 terms1["total"].values()
#             ).real

#         else:

#             P_d1 = boson_pressure_func(
#                 point1,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#             ).real

#         # ========================================================
#         # Total pressure
#         # ========================================================

#         P0 = P_q0 + P_d0
#         P1 = P_q1 + P_d1

#         # ========================================================
#         # Susceptibilities
#         # ========================================================

#         denominator = args.dmu**2 * T**2

#         chi2_q = (
#             2.0 * (P_q1 - P_q0) / denominator
#         )

#         chi2_d = (
#             2.0 * (P_d1 - P_d0) / denominator
#         )

#         chi2 = chi2_q + chi2_d

#         # --------------------------------------------------------
#         # Individual contributions at mu = 0 and their chi_2
#         # --------------------------------------------------------

#         if use_terms:

#             chi2_re = (
#                 2.0 * (P_re1 - P_re0) / denominator
#             )

#             chi2_im = (
#                 2.0 * (P_im1 - P_im0) / denominator
#             )

#             chi2_terms_total = (
#                 2.0 * (P_d1 - P_d0) / denominator
#             )

#             # Save only mu=0 pressure contributions.
#             # Also save their corresponding susceptibilities.
#             term_rows.append(
#                 (
#                     T,
#                     P_re0,
#                     P_im0,
#                     P_d0,
#                     chi2_re,
#                     chi2_im,
#                     chi2_terms_total,
#                 )
#             )

#         # ========================================================
#         # Save main thermodynamic results
#         # ========================================================

#         l = warm0[0]

#         rows.append(
#             (
#                 T,
#                 l,
#                 point0["sigma"],
#                 P_q0,
#                 P_d0,
#                 P0,
#                 P_q0 / T**4,
#                 P_d0 / T**4,
#                 P0 / T**4,
#                 chi2_q,
#                 chi2_d,
#                 chi2,
#             )
#         )

#         # ========================================================
#         # Console output
#         # ========================================================

#         if use_terms:

#             print(
#                 f"T={T:5.1f}  "
#                 f"l={l:.4f}  "
#                 f"sigma={point0['sigma']:8.3f}  "
#                 f"Pq={P_q0:+.6e}  "
#                 f"Pd={P_d0:+.6e}  "
#                 f"Re={P_re0:+.6e}  "
#                 f"Im={P_im0:+.6e}  "
#                 f"chi2_Re={chi2_re:+.6e}  "
#                 f"chi2_Im={chi2_im:+.6e}  "
#                 f"chi2_d={chi2_d:+.6e}  "
#                 f"chi2={chi2:+.6e}  "
#                 f"[{time.perf_counter() - t0:.1f}s]",
#                 flush=True,
#             )

#         else:

#             print(
#                 f"T={T:5.1f}  "
#                 f"l={l:.4f}  "
#                 f"sigma={point0['sigma']:8.3f}  "
#                 f"Pq={P_q0:+.6e}  "
#                 f"Pd={P_d0:+.6e}  "
#                 f"P={P0:+.6e}  "
#                 f"chi2_q={chi2_q:+.6e}  "
#                 f"chi2_d={chi2_d:+.6e}  "
#                 f"chi2={chi2:+.6e}  "
#                 f"[{time.perf_counter() - t0:.1f}s]",
#                 flush=True,
#             )

#     # ============================================================
#     # Save main CSV
#     # ============================================================

#     arr = np.asarray(rows)

#     header = (
#         "T,l,sigma,P_q,P_diq,P_total,"
#         "P_q_over_T4,P_diq_over_T4,P_total_over_T4,"
#         "chi2_q,chi2_diq,chi2_total"
#     )

#     np.savetxt(
#         args.out + ".csv",
#         arr,
#         delimiter=",",
#         header=header,
#         comments="",
#     )

#     print(f"# wrote {args.out}.csv")

#     # ============================================================
#     # Save mu=0 pressure terms and their susceptibilities
#     # ============================================================

#     if use_terms:

#         terms = np.asarray(term_rows)

#         term_header = (
#             "T,"
#             "P_Re_mu0,"
#             "P_Im_mu0,"
#             "P_diq_total_mu0,"
#             "chi2_Re,"
#             "chi2_Im,"
#             "chi2_diq_total"
#         )

#         np.savetxt(
#             args.out + "_terms.csv",
#             terms,
#             delimiter=",",
#             header=term_header,
#             comments="",
#         )

#         print(f"# wrote {args.out}_terms.csv")

#     # ============================================================
#     # Plotting
#     # ============================================================

#     import matplotlib

#     matplotlib.use("Agg")

#     import matplotlib.pyplot as plt

#     fig, axes = plt.subplots(
#         1,
#         2,
#         figsize=(14, 5.5),
#     )

#     # ============================================================
#     # Left panel: Pressure / T^4 at mu = 0
#     # ============================================================

#     ax = axes[0]

#     ax.plot(
#         arr[:, 0],
#         arr[:, 6],
#         "o-",
#         label="quarks",
#     )

#     if use_terms:

#         terms = np.asarray(term_rows)

#         T_values = terms[:, 0]
#         T2 = T_values**2
#         T4 = T_values**4

#         P_re0 = terms[:, 1]
#         P_im0 = terms[:, 2]
#         P_d0 = terms[:, 3]

#         ax.plot(
#             T_values,
#             P_re0 / T4,
#             "s:",
#             label=r"$\mathrm{Re}(n_b)\mathrm{Re}(\mathrm{Disc})$",
#         )

#         ax.plot(
#             T_values,
#             P_im0 / T4,
#             "^-.",
#             label=r"$-\mathrm{Im}(n_b)\mathrm{Im}(\mathrm{Disc})$",
#         )

#         ax.plot(
#             T_values,
#             P_d0 / T4,
#             "d-",
#             label="diquark total",
#         )

#         ax.plot(
#             T_values,
#             (arr[:, 3] + P_d0) / T4,
#             "k--",
#             label="quarks + diquarks",
#         )

#     else:

#         ax.plot(
#             arr[:, 0],
#             arr[:, 7],
#             "s-",
#             label="diquarks",
#         )

#         ax.plot(
#             arr[:, 0],
#             arr[:, 8],
#             "k--",
#             label="quarks + diquarks",
#         )

#     ax.set_xlabel(r"$T$ [MeV]")
#     ax.set_ylabel(r"$P/T^4$")
#     ax.set_title(r"Pressure at $\mu=0$")
#     ax.legend(fontsize=8)

#     # ============================================================
#     # Right panel: chi_2 contributions
#     # ============================================================

#     ax = axes[1]

#     ax.plot(
#         arr[:, 0],
#         arr[:, 9],
#         "o-",
#         label="quarks",
#     )

#     if use_terms:

#         terms = np.asarray(term_rows)

#         T_values = terms[:, 0]

#         chi2_re = terms[:, 4]
#         chi2_im = terms[:, 5]
#         chi2_diq = terms[:, 6]

#         ax.plot(
#             T_values,
#             chi2_re,
#             "s:",
#             label=r"$\chi_2$ from $\mathrm{Re}(n_b)\mathrm{Re}(\mathrm{Disc})$",
#         )

#         ax.plot(
#             T_values,
#             chi2_im,
#             "^-.",
#             label=r"$\chi_2$ from $-\mathrm{Im}(n_b)\mathrm{Im}(\mathrm{Disc})$",
#         )

#         ax.plot(
#             T_values,
#             chi2_diq,
#             "d-",
#             label="diquark total",
#         )

#         ax.plot(
#             T_values,
#             arr[:, 11],
#             "k--",
#             label="quarks + diquarks",
#         )

#     else:

#         ax.plot(
#             arr[:, 0],
#             arr[:, 10],
#             "s-",
#             label="diquarks",
#         )

#         ax.plot(
#             arr[:, 0],
#             arr[:, 11],
#             "k--",
#             label="quarks + diquarks",
#         )

#     ax.set_xlabel(r"$T$ [MeV]")
#     ax.set_ylabel(
#         r"$\chi_2=T^{-2}\,\partial^2P/\partial\mu^2$"
#     )
#     ax.set_title(r"Susceptibility contributions")
#     ax.legend(fontsize=8)

#     # ============================================================
#     # Formatting and saving
#     # ============================================================

#     for ax in axes:

#         ax.axhline(
#             0.0,
#             color="k",
#             linewidth=0.5,
#         )

#         ax.grid(alpha=0.3)

#     model = "PNJL" if args.polyakov else "NJL"

#     fig.suptitle(
#         rf"Non-local {model} + {args.Boson} thermodynamics"
#     )

#     fig.tight_layout()

#     fig.savefig(
#         args.out + ".png",
#         dpi=150,
#     )

#     print(f"# wrote {args.out}.png")


# if __name__ == "__main__":
#     main()









# import os
# import time
# import argparse
# import inspect

# import numpy as np
# import matplotlib

# matplotlib.use("Agg")
# import matplotlib.pyplot as plt


# def main():

#     # =========================================================
#     # Arguments
#     # =========================================================

#     ap = argparse.ArgumentParser()

#     ap.add_argument(
#         "--validate",
#         action="store_true",
#     )

#     ap.add_argument(
#         "--Boson",
#         choices=["pion", "diquark", "diquark_exact"],
#         default="diquark",
#         help="Choose bosonic channel",
#     )

#     # ---------------------------------------------------------
#     # FIXED TEMPERATURE
#     # ---------------------------------------------------------

#     ap.add_argument(
#         "--T0",
#         type=float,
#         default=130.0,
#         help="Fixed temperature T0 [MeV]",
#     )

#     # ---------------------------------------------------------
#     # MU SCAN
#     # ---------------------------------------------------------

#     ap.add_argument(
#         "--mu",
#         type=float,
#         nargs="+",
#         default=list(np.arange(0.0, 600.0, 25.0)),
#         help="Chemical potential values [MeV]",
#     )

#     ap.add_argument(
#         "--gv",
#         type=float,
#         default=1,
#     )

#     ap.add_argument(
#         "--gd",
#         type=float,
#         default=1,
#     )

#     ap.add_argument(
#         "--aS",
#         type=int,
#         default=5,
#         help="Scalar form-factor mode",
#     )

#     ap.add_argument(
#         "--aV",
#         type=int,
#         default=5,
#         help="Vector form-factor mode",
#     )

#     ap.add_argument(
#         "--aD",
#         type=int,
#         default=5,
#         help="Diquark form-factor mode",
#     )

#     ap.add_argument(
#         "--N_p",
#         type=int,
#         default=384,
#     )

#     ap.add_argument(
#         "--dz",
#         type=float,
#         default=1.5,
#     )

#     ap.add_argument(
#         "--device",
#         default="cuda",
#     )

#     ap.add_argument(
#         "--polyakov",
#         action=argparse.BooleanOptionalAction,
#         default=True,
#         help="Use PNJL Polyakov loop. "
#              "Disable for NJL (l=lbar=1).",
#     )

#     ap.add_argument(
#         "--terms",
#         action=argparse.BooleanOptionalAction,
#         default=False,
#         help="Separate pressure contributions when supported.",
#     )

#     ap.add_argument(
#         "--out",
#         default=os.path.join(
#             HERE,
#             "torch_deltaP_mu",
#         ),
#     )

#     args = ap.parse_args()

#     # =========================================================
#     # Validation
#     # =========================================================

#     if args.validate:
#         validate(args.device)
#         return

#     # =========================================================
#     # Fixed temperature
#     # =========================================================

#     T0 = args.T0

#     print()
#     print("=" * 72)
#     print(
#         f"Calculating Delta P(mu) = P(T0,mu) - P(T0,0)"
#     )
#     print(
#         f"T0 = {T0:.3f} MeV"
#     )
#     print("=" * 72)
#     print()

#     # =========================================================
#     # Select bosonic pressure function
#     # =========================================================

#     if args.Boson == "pion":

#         boson_pressure_func = Pion_pressure

#     elif args.Boson == "diquark":

#         boson_pressure_func = diquark_pressure

#     elif args.Boson == "diquark_exact":

#         boson_pressure_func = diquarkExact_pressure

#     else:

#         raise ValueError(
#             f"Unknown bosonic channel: {args.Boson}"
#         )

#     # Check whether the pressure function supports terms=True
#     has_terms = (
#         "terms"
#         in inspect.signature(
#             boson_pressure_func
#         ).parameters
#     )

#     use_terms = args.terms and has_terms

#     if args.terms and not has_terms:
#         print(
#             "# WARNING: selected bosonic pressure "
#             "function does not support terms=True."
#         )
#         print("# Using total bosonic pressure instead.")

#     # =========================================================
#     # MU = 0
#     # =========================================================
#     #
#     # We need P(T0,0) once.
#     #
#     # Note:
#     #
#     #     P(T,mu) = P_q(T,mu) + P_d(T,mu)
#     #
#     # Therefore
#     #
#     #     DeltaP =
#     #       [P_q(mu)-P_q(0)]
#     #       +
#     #       [P_d(mu)-P_d(0)]
#     #
#     # =========================================================

#     print(f"Solving reference point: T={T0:.3f}, mu=0")

#     t_start = time.perf_counter()

#     point0, warm0 = solve_point(
#         2,
#         0.0,
#         args.aS,
#         args.aV,
#         args.aD,
#         gv=args.gv,
#         gd=args.gd,
#         warm_start=None,
#         polyakov=args.polyakov,
#     )

#     # ---------------------------------------------------------
#     # Quark contribution at mu=0
#     # ---------------------------------------------------------

#     if args.polyakov:

#         V_q0 = nl.Potential_PNJL(
#             warm0,
#             T0,
#             0.0,
#             270,
#         )

#     else:

#         V_q0 = nl.Potential_NJL(
#             warm0[2:],
#             T0,
#             0.0,
#         )

#     P_q0 = -V_q0/197.3269804**3

#     # ---------------------------------------------------------
#     # Bosonic contribution at mu=0
#     # ---------------------------------------------------------

#     if use_terms:

#         terms0 = boson_pressure_func(
#             point0,
#             device=args.device,
#             N_p=args.N_p,
#             dz_deposit=args.dz,
#             terms=True,
#         )

#         P_d0 = sum(
#             terms0["total"].values()
#         ).real/197.3269804**3

#     else:

#         terms0 = None

#         P_d0 = boson_pressure_func(
#             point0,
#             device=args.device,
#             N_p=args.N_p,
#             dz_deposit=args.dz,
#         ).real

#     # ---------------------------------------------------------
#     # Total pressure at mu=0
#     # ---------------------------------------------------------

#     P0 = P_q0 + P_d0

#     print(
#         f"T={T0:.3f}  "
#         f"mu=0.000  "
#         f"l={warm0[0]:.6f}  "
#         f"sigma={point0['sigma']:.6f}  "
#         f"Pq={P_q0:+.8e}  "
#         f"Pd={P_d0:+.8e}  "
#         f"P={P0:+.8e}"
#     )

#     print(
#         f"# reference calculation: "
#         f"{time.perf_counter() - t_start:.2f} s"
#     )

#     # =========================================================
#     # Storage
#     # =========================================================

#     rows = []

#     # Optional decomposition
#     term_rows = []

#     # ---------------------------------------------------------
#     # Store mu=0 explicitly
#     # ---------------------------------------------------------

#     rows.append(
#         (
#             0.0,
#             warm0[0],
#             point0["sigma"],
#             P_q0,
#             P_d0,
#             P0,
#             0.0,  # Delta P_q
#             0.0,  # Delta P_d
#             0.0,  # Delta P
#         )
#     )

#     # =========================================================
#     # Scan over chemical potential
#     # =========================================================
#     #
#     # Warm-start each point from the previous mu.
#     #
#     # =========================================================

#     warm = warm0

#     for mu in args.mu:

#         # Avoid solving mu=0 twice
#         if np.isclose(mu, 0.0):

#             continue

#         t0 = time.perf_counter()

#         # -----------------------------------------------------
#         # Mean-field solution
#         # -----------------------------------------------------

#         point, warm = solve_point(
#             T0,
#             mu,
#             args.aS,
#             args.aV,
#             args.aD,
#             gv=args.gv,
#             gd=args.gd,
#             warm_start=warm,
#             polyakov=args.polyakov,
#         )

#         sol = warm

#         # -----------------------------------------------------
#         # Quark pressure
#         # -----------------------------------------------------

#         if args.polyakov:

#             V_q = nl.Potential_PNJL(
#                 sol,
#                 T0,
#                 mu,
#                 270,
#             )

#         else:

#             V_q = nl.Potential_NJL(
#                 sol[2:],
#                 T0,
#                 mu,
#             )

#         P_q = -V_q/197.3269804**3

#         # -----------------------------------------------------
#         # Bosonic pressure
#         # -----------------------------------------------------

#         if use_terms:

#             terms = boson_pressure_func(
#                 point,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#                 terms=True,
#             )

#             P_d = sum(
#                 terms["total"].values()
#             ).real/197.3269804**3

#         else:

#             terms = None

#             P_d = boson_pressure_func(
#                 point,
#                 device=args.device,
#                 N_p=args.N_p,
#                 dz_deposit=args.dz,
#             ).real/197.3269804**3

#         # -----------------------------------------------------
#         # Total pressure
#         # -----------------------------------------------------

#         P = P_q + P_d

#         # =====================================================
#         # Desired quantity
#         #
#         # Delta P(mu)
#         #     = P(T0,mu) - P(T0,0)
#         #
#         # =====================================================

#         DeltaP_q = P_q - P_q0
#         DeltaP_d = P_d - P_d0
#         DeltaP = P - P0

#         # -----------------------------------------------------
#         # Store
#         # -----------------------------------------------------

#         rows.append(
#             (
#                 mu,
#                 warm[0],
#                 point["sigma"],
#                 P_q,
#                 P_d,
#                 P,
#                 DeltaP_q,
#                 DeltaP_d,
#                 DeltaP,
#             )
#         )

#         # -----------------------------------------------------
#         # Store terms if requested
#         # -----------------------------------------------------

#         if use_terms:

#             angle = sum(
#                 terms["Re_nb_Re_Disc"].values()
#             ).real

#             magnitude = sum(
#                 terms["-Im_nb_Im_Disc"].values()
#             ).real

#             total = sum(
#                 terms["total"].values()
#             ).real

#             term_rows.append(
#                 (
#                     mu,
#                     angle,
#                     magnitude,
#                     total,
#                 )
#             )

#         # -----------------------------------------------------
#         # Print
#         # -----------------------------------------------------

#         print(
#             f"T={T0:6.1f}  "
#             f"mu={mu:7.2f}  "
#             f"l={warm[0]:.6f}  "
#             f"sigma={point['sigma']:9.4f}  "
#             f"Pq={P_q:+.6e}  "
#             f"Pd={P_d:+.6e}  "
#             f"P={P:+.6e}  "
#             f"DeltaP={DeltaP:+.6e}  "
#             f"[{time.perf_counter() - t0:.1f}s]",
#             flush=True,
#         )

#     # =========================================================
#     # Convert to numpy
#     # =========================================================

#     arr = np.array(rows)

#     # Sort by mu in case args.mu was not ordered
#     arr = arr[np.argsort(arr[:, 0])]

#     # =========================================================
#     # Save CSV
#     # =========================================================

#     csv_file = (
#         args.out
#         + f"_T{T0:g}.csv"
#     )

#     np.savetxt(
#         csv_file,
#         arr,
#         delimiter=",",
#         header=(
#             "mu,l,sigma,"
#             "P_q,P_diq,P_total,"
#             "DeltaP_q,DeltaP_diq,DeltaP"
#         ),
#         comments="",
#     )

#     print()
#     print(f"# wrote {csv_file}")
#     # =========================================================
#     # Plot 1:
#     #
#     # Delta P_q, Delta P_d, Delta P
#     #
#     # =========================================================

#     fig, ax = plt.subplots(
#         figsize=(7, 5)
#     )

#     ax.plot(
#         arr[:, 0],
#         arr[:, 6],
#         "o-",
#         linewidth=1.8,
#         markersize=5,
#         label=r"$\Delta P_q$",
#     )

#     ax.plot(
#         arr[:, 0],
#         arr[:, 7],
#         "s-",
#         linewidth=1.8,
#         markersize=5,
#         label=r"$\Delta P_d$",
#     )

#     ax.plot(
#         arr[:, 0],
#         arr[:, 8],
#         "k--",
#         linewidth=2.2,
#         label=r"$\Delta P$",
#     )

#     ax.set_xlabel(
#         r"$\mu$ [MeV]"
#     )

#     ax.set_ylabel(
#         r"$\Delta P$ [MeV/fm$^3$]"
#     )

#     ax.set_title(
#         rf"$T_0={T0:g}$ MeV"
#     )

#     ax.axhline(
#         0.0,
#         color="k",
#         linewidth=0.7,
#     )

#     ax.grid(
#         alpha=0.3
#     )

#     ax.legend()

#     fig.tight_layout()

#     png_file = (
#         args.out
#         + f"_T{T0:g}_DeltaP.png"
#     )

#     fig.savefig(
#         png_file,
#         dpi=150,
#         bbox_inches="tight",
#     )

#     plt.close(fig)

#     print(
#         f"# wrote {png_file}"
#     )


#     # =========================================================
#     # Plot 2:
#     #
#     # ONLY Delta P_d
#     #
#     # =========================================================

#     fig, ax = plt.subplots(
#         figsize=(7, 5)
#     )

#     ax.plot(
#         arr[:, 0],
#         arr[:, 7],
#         "s-",
#         color="tab:blue",
#         linewidth=2.0,
#         markersize=5,
#         label=r"$\Delta P_d$",
#     )

#     ax.set_xlabel(
#         r"$\mu$ [MeV]"
#     )

#     ax.set_ylabel(
#         r"$\Delta P_d$ [MeV/fm$^3$]"
#     )

#     ax.set_title(
#         rf"$\Delta P_d=P_d(T_0,\mu)-P_d(T_0,0)$, "
#         rf"$T_0={T0:g}$ MeV"
#     )

#     ax.axhline(
#         0.0,
#         color="k",
#         linewidth=0.7,
#     )

#     ax.grid(
#         alpha=0.3
#     )

#     ax.legend()

#     fig.tight_layout()

#     png_diquark = (
#         args.out
#         + f"_T{T0:g}_DeltaPd.png"
#     )

#     fig.savefig(
#         png_diquark,
#         dpi=150,
#         bbox_inches="tight",
#     )

#     plt.close(fig)

#     print(
#         f"# wrote {png_diquark}"
#     )

# if __name__ == "__main__":
#     main()



# if __name__ == "__main__":

#     import numpy as np
#     import matplotlib.pyplot as plt
#     import torch

#     # ============================================================
#     # PARAMETERS
#     # ============================================================

#     mu_max = 700.0
#     aS, aV, aD = 5, 5, 5
#     gv, gd = 1.0, 1.0
#     T0 = 270.0
#     polyakov = False
#     device = "cuda"

#     N_p, N_k, n_gl = 384, 64, 64

#     T = 2.0
#     mus = np.linspace(0.0, mu_max, 50)

#     HBARC = 197.3269804
#     MEV4_TO_MEV_FM3 = 1.0 / HBARC**3

#     # ============================================================
#     # QUARK PRESSURE DATA
#     # ============================================================

#     mu_quark = np.array([
#         0, 10, 20, 30, 40, 50, 60, 70, 80, 90,
#         100, 110, 120, 130, 140, 150, 160, 170, 180, 190,
#         200, 210, 220, 230, 240, 250, 260, 270, 280, 290,
#         300, 310, 320, 330, 340, 350, 360, 370, 380, 390,
#         400, 410, 420, 430, 440, 450, 460, 470, 480, 490,
#         500, 510, 520, 530, 540, 550, 560, 570, 580, 590,
#         600, 610, 620, 630, 640, 650, 660, 670, 680, 690, 700
#     ], dtype=float)

#     pressure_quark = np.array([
#         0.000000000000000000e+00,
#         -5.585385973935295759e-12,
#         -5.213026909006275342e-12,
#         -5.585385973935295759e-12,
#         -5.585385973935295759e-12,
#         -5.213026909006275342e-12,
#         6.205984415483661169e-13,
#         3.723590649290197105e-13,
#         1.241196883096732284e-13,
#         -4.964787532386929137e-13,
#         -6.330104103793334978e-12,
#         -6.330104103793334978e-12,
#         -6.578343480412681384e-12,
#         -6.578343480412681384e-12,
#         8.663554244015191198e-11,
#         8.638730306353256234e-11,
#         9.222092841408720774e-11,
#         9.197268903746785810e-11,
#         9.755807501140315386e-11,
#         9.718571594647413587e-11,
#         1.895307640488710120e-10,
#         1.845659765164840968e-10,
#         1.897790034254903745e-10,
#         1.897790034254903745e-10,
#         1.895307640488710120e-10,
#         1.840694977632453975e-10,
#         9.308976623225492501e-11,
#         8.762849994662929761e-11,
#         9.321388592056459336e-11,
#         8.440138805057779432e-12,
#         6.037181639382505637e-10,
#         9.182014594053528067e-08,
#         1.337536921958877273e-05,
#         1.933689015810382021e-03,
#         1.717656143712656203e+01,
#         2.781298697479455129e+01,
#         3.946650972114021982e+01,
#         5.217792161662310946e+01,
#         6.599567968696401010e+01,
#         8.097312403859172036e+01,
#         9.716711519950568743e+01,
#         1.146373026534974997e+02,
#         1.334457041060090319e+02,
#         1.536564511599283946e+02,
#         1.753356277650759409e+02,
#         1.985511649839158963e+02,
#         2.233727697720879632e+02,
#         2.498718754777214599e+02,
#         2.781216072641786923e+02,
#         3.081967566633152273e+02,
#         3.401737632213887537e+02,
#         3.741307006124119994e+02,
#         4.101472662172733408e+02,
#         4.483047732119819671e+02,
#         4.886861442280002166e+02,
#         5.313759065535915624e+02,
#         5.764601884536517673e+02,
#         6.240267157591317755e+02,
#         6.741648097757388314e+02,
#         7.269653850225517999e+02,
#         7.825209476565395335e+02,
#         8.409255942462923485e+02,
#         9.022750104443149439e+02,
#         9.666664702859367253e+02,
#         1.034198835294306264e+03,
#         1.104972553729635138e+03,
#         1.179089660262412508e+03,
#         1.256653775278269677e+03,
#         1.337770104564797066e+03,
#         1.422545439019697824e+03,
#         1.511088154261341742e+03,
#     ], dtype=float)

#        # ============================================================
#     # PRESSURE FUNCTIONS
#     # ============================================================

#     def calculate_pressure(T, mu, q_max, pressure_function):

#         point, _ = solve_point(
#             T=T, mu=mu,
#             aS=aS, aV=aV, aD=aD,
#             gv=gv, gd=gd,
#             T0=T0, polyakov=polyakov,
#         )

#         value = pressure_function(
#             point,
#             device=device,
#             q_max=q_max,
#             n_gl=n_gl,
#             N_p=N_p,
#             N_k=N_k,
#             dz_deposit=1.0,
#             return_per_q=False,
#             anti_distinct=True,
#         )

#         return np.real(value)

#     # ============================================================
#     # REFERENCE POINT AND CUTOFF
#     # ============================================================

#     print("\nCalculating reference point P(0,0)...")

#     point_00, _ = solve_point(
#         T=0.0, mu=0.0,
#         aS=aS, aV=aV, aD=aD,
#         gv=gv, gd=gd,
#         T0=T0, polyakov=polyakov,
#     )

#     Lambda = point_00["Lambda"]

#     n_values = [1.0]
#     q_max_values = [n * Lambda for n in n_values]

#     print(f"Lambda = {Lambda:.10e} MeV")

#     # ============================================================
#     # REFERENCE PRESSURES
#     # ============================================================

#     P00_diquark = {}
#     P00_pion = {}
#     P00_sigma = {}

#     for n, q_max in zip(n_values, q_max_values):

#         print(f"\nReference pressures: n={n:g}, q_max={q_max:.8g}")

#         # --------------------------------------------------------
#         # DIQUARK
#         # --------------------------------------------------------

#         P00_diquark[n] = calculate_pressure(
#             0.0, 0.0, q_max,
#             diquark_pressure_Negative_Holes_no_bose,
#         )

#         if device == "cuda":
#             torch.cuda.empty_cache()

#         # --------------------------------------------------------
#         # PION
#         # --------------------------------------------------------

#         P00_pion[n] = calculate_pressure(
#             0.0, 0.0, q_max,
#             Pion_pressure_Negative_Holes_no_bose,
#         )

#         if device == "cuda":
#             torch.cuda.empty_cache()

#         # --------------------------------------------------------
#         # SIGMA
#         # --------------------------------------------------------

#         P00_sigma[n] = calculate_pressure(
#             0.0, 0.0, q_max,
#             Sigma_pressure_Negative_Holes_no_bose,
#         )

#         if device == "cuda":
#             torch.cuda.empty_cache()

#         # --------------------------------------------------------
#         # PRINT REFERENCE PRESSURES
#         # --------------------------------------------------------

#         print(
#             f"Diquark P00 = {P00_diquark[n]:.8e} MeV^4 | "
#             f"{P00_diquark[n] * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#         )

#         print(
#             f"Pion P00    = {P00_pion[n]:.8e} MeV^4 | "
#             f"{P00_pion[n] * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#         )

#         print(
#             f"Sigma P00   = {P00_sigma[n]:.8e} MeV^4 | "
#             f"{P00_sigma[n] * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#         )

#     # ============================================================
#     # PRESSURE SCAN
#     # ============================================================

#     results_diquark = {}
#     results_pion = {}
#     results_sigma = {}

#     for n, q_max in zip(n_values, q_max_values):

#         values_diquark = []
#         values_pion = []
#         values_sigma = []

#         print(f"\nScanning q_max={q_max:.8g} MeV, n={n:g}")

#         for mu in mus:

#             print(f"\nT={T:.3f} MeV, mu={mu:.3f} MeV")

#             # ----------------------------------------------------
#             # DIQUARK PRESSURE
#             # ----------------------------------------------------

#             P_diquark = calculate_pressure(
#                 T, mu, q_max,
#                 diquark_pressure_Negative_Holes_no_bose,
#             )

#             if device == "cuda":
#                 torch.cuda.empty_cache()

#             # ----------------------------------------------------
#             # PION PRESSURE
#             # ----------------------------------------------------

#             P_pion = calculate_pressure(
#                 T, mu, q_max,
#                 Pion_pressure_Negative_Holes_no_bose,
#             )

#             if device == "cuda":
#                 torch.cuda.empty_cache()

#             # ----------------------------------------------------
#             # SIGMA PRESSURE
#             # ----------------------------------------------------

#             P_sigma = calculate_pressure(
#                 T, mu, q_max,
#                 Sigma_pressure_Negative_Holes_no_bose,
#             )

#             if device == "cuda":
#                 torch.cuda.empty_cache()

#             # ----------------------------------------------------
#             # STORE RESULTS
#             # ----------------------------------------------------

#             values_diquark.append(P_diquark)
#             values_pion.append(P_pion)
#             values_sigma.append(P_sigma)

#             # ----------------------------------------------------
#             # SUBTRACT REFERENCE PRESSURES
#             # ----------------------------------------------------

#             dP_diquark = P_diquark - P00_diquark[n]
#             dP_pion = P_pion - P00_pion[n]
#             dP_sigma = P_sigma - P00_sigma[n]

#             # ----------------------------------------------------
#             # PRINT PRESSURE DIFFERENCES
#             # ----------------------------------------------------

#             print(
#                 f"Diquark P-P00 = {dP_diquark:.8e} MeV^4 | "
#                 f"{dP_diquark * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#             )

#             print(
#                 f"Pion P-P00    = {dP_pion:.8e} MeV^4 | "
#                 f"{dP_pion * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#             )

#             print(
#                 f"Sigma P-P00   = {dP_sigma:.8e} MeV^4 | "
#                 f"{dP_sigma * MEV4_TO_MEV_FM3:.8e} MeV/fm^3"
#             )

#         # --------------------------------------------------------
#         # SAVE SCAN RESULTS
#         # --------------------------------------------------------

#         results_diquark[n] = np.asarray(values_diquark)
#         results_pion[n] = np.asarray(values_pion)
#         results_sigma[n] = np.asarray(values_sigma)

#     # ============================================================
#     # FIGURE: DIQUARK + PION + SIGMA + QUARK PRESSURE
#     # ============================================================

#     plt.rcParams.update({"font.size": 16})

#     plt.figure(figsize=(12, 8))

#     for n in n_values:

#         # --------------------------------------------------------
#         # PRESSURE DIFFERENCES IN MeV/fm^3
#         # --------------------------------------------------------

#         dP_diquark = (
#             results_diquark[n] - P00_diquark[n]
#         ) * MEV4_TO_MEV_FM3

#         dP_pion = (
#             results_pion[n] - P00_pion[n]
#         ) * MEV4_TO_MEV_FM3

#         dP_sigma = (
#             results_sigma[n] - P00_sigma[n]
#         ) * MEV4_TO_MEV_FM3

#         # --------------------------------------------------------
#         # DIQUARK
#         # --------------------------------------------------------

#         plt.plot(
#             mus, dP_diquark, "o-",
#             lw=2, ms=5,
#             label=rf"Diquark: $q_{{\max}}={n:g}\Lambda$",
#         )

#         # --------------------------------------------------------
#         # PION
#         # --------------------------------------------------------

#         plt.plot(
#             mus, dP_pion, "s-",
#             lw=2, ms=5,
#             label=rf"Pion: $q_{{\max}}={n:g}\Lambda$",
#         )

#         # --------------------------------------------------------
#         # SIGMA
#         # --------------------------------------------------------

#         plt.plot(
#             mus, dP_sigma, "^-",
#             lw=2, ms=5,
#             label=rf"Sigma: $q_{{\max}}={n:g}\Lambda$",
#         )

#     # ------------------------------------------------------------
#     # QUARK PRESSURE
#     # ------------------------------------------------------------

#     plt.plot(
#         mu_quark, pressure_quark,
#         color="black", lw=2.8,
#         label="Quark",
#     )

#     # ------------------------------------------------------------
#     # FIGURE SETTINGS
#     # ------------------------------------------------------------

#     plt.axhline(0.0, color="black", lw=1, alpha=0.5)

#     plt.xlabel(r"$\mu$ [MeV]")
#     plt.ylabel(r"$P$ [MeV/fm$^3$]")

#     plt.title(
#         rf"Diquark, pion, sigma, and quark pressure "
#         rf"at $T={T:g}$ MeV"
#     )

#     plt.grid(alpha=0.3)
#     plt.legend()
#     plt.tight_layout()
#     plt.show()
