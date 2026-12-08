#!/usr/bin/env python
"""Regression check for the gap solver and the torch pressure pipeline.

Run after any change to make sure the physics output did not move:

    python scripts/regression_check.py            # compare with reference
    python scripts/regression_check.py --update   # (re)write the reference

What is checked (reference in regression_reference.json next to this file):
  * gap solutions x = (l, lbar, sigma, omega) from MeanField_Potential
    (the solver Fluc-Pressure.py uses), PNJL and NJL;
  * Pion, Sigma (via PionSigma_pressure and the separate functions) and
    Diquark pressures, schemes 1 and 2, with and without Landau damping.

Pressures are recomputed from the STORED gap solutions, so a gap-solver
change shows up only in the gap section and a pipeline change only in the
pressure section. Production integration settings are used (N_p=584,
N_k=90, dz=0.5); a full run takes about 1-2 minutes on an RTX 3050.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import MeanField_Potential as mf
import torch_thermo_diquark as th

REF = os.path.join(HERE, "regression_reference.json")

KW = dict(N_p=584, N_k=90, dz_deposit=0.5)

# (label, T, mu, aS, polyakov)
CASES = [
    ("PNJL_T180_mu90_aS5", 180, 90.0, 5, True),
    ("PNJL_T220_mu0_aS5", 220, 0.0, 5, True),
    ("PNJL_T160_mu160_aS6", 160, 160.0, 6, True),
    ("NJL_T180_mu90_aS5", 180, 90.0, 5, False),
    ("NJL_T180_mu0_aS0", 180, 0.0, 0, False),
]
GV, GD = 1.0, 1.0


def point_from_x(x, T, mu, aS, polyakov):
    """Calculator input dict from a stored gap solution (no solving)."""
    Lambda, Gs, m0 = mf.variable_map[str(aS)]
    l, lbar, sigma, omega = x
    return dict(
        sigma=sigma, omega=omega, l=l, lbar=lbar,
        fugacities=[complex(v) for v in mf.roots(l, lbar)],
        Lambda=Lambda, Gs=Gs, m0=m0, T=T, mu=mu, Gd=GD * Gs,
        a_S=aS, a_V=aS, a_D=aS,
    )


def pressures(point, device):
    out = {}
    for scheme in (1, 2):
        fp, fs, fd = {
            1: (th.Pion_pressure_schemeI, th.Sigma_pressure_schemeI,
                th.diquark_pressure_schemeI),
            2: (th.Pion_pressure, th.Sigma_pressure, th.diquark_pressure),
        }[scheme]
        for L in (False, True):
            tag = f"s{scheme}_L{int(L)}"
            p, s = th.PionSigma_pressure(point, Landau=L, scheme=scheme,
                                         device=device, **KW)
            out[f"PionSigma_pion_{tag}"] = p
            out[f"PionSigma_sigma_{tag}"] = s
            out[f"Pion_{tag}"] = complex(fp(point, Landau=L, device=device, **KW)).real
            out[f"Sigma_{tag}"] = complex(fs(point, Landau=L, device=device, **KW)).real
            out[f"Diquark_{tag}"] = complex(fd(point, Landau=L, device=device, **KW)).real
    return out


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Regression check for the gap solver (MeanField_Potential.solve_point)\n"
            "and the torch pressure pipeline (torch_thermo_diquark).\n\n"
            "Fixed test points (T, mu in MeV; aS = aV = aD = parameter state /\n"
            "form-factor mode; Gv = Gd = 1 x Gs):\n"
            "  PNJL  T=180 mu=90 aS=5 | T=220 mu=0 aS=5 | T=160 mu=160 aS=6\n"
            "  NJL   T=180 mu=90 aS=5 | T=180 mu=0 aS=0\n"
            "For each point: gap solution x = (l, lbar, sigma, omega), and the\n"
            "Pion, Sigma (PionSigma_pressure and the separate functions) and\n"
            "Diquark pressures [MeV^4] for scheme 1 and 2, Landau damping off/on\n"
            "(20 numbers per point). Pressures are always recomputed from the\n"
            "STORED reference gap solution, so a gap-solver change shows up only\n"
            "in the gap section. NJL points use the dedicated NJL diquark\n"
            "calculator (point['polyakov']=False). Integration settings:\n"
            "N_p=584, N_k=90, dz_deposit=0.5 MeV (production).\n\n"
            "Reference file: regression_reference.json next to this script\n"
            "(read in compare mode, overwritten with --update). Device: cuda if\n"
            "available, else mps (float32: compare only against an MPS\n"
            "reference), else cpu. Takes ~1-2 min on an RTX 3050.\n\n"
            "Exit status 0 = PASSED, 1 = FAILED (lists every quantity outside\n"
            "tolerance, plus PionSigma vs separate-function mismatches)."),
        epilog=(
            "examples:\n"
            "  python regression_check.py                      # compare with reference\n"
            "  python regression_check.py --update             # (re)write the reference\n"
            "  python regression_check.py --tol-pressure 1e-6  # looser pressure check,\n"
            "                                                  # e.g. after enabling torch.compile\n"
            "  SU2_TORCH_COMPILE=off python regression_check.py  # force eager kernels"))
    ap.add_argument("--update", action="store_true",
                    help="do not compare: recompute everything from fresh gap "
                         "solutions and overwrite regression_reference.json "
                         "with the current results (tolerances are ignored)")
    ap.add_argument("--tol-gap", type=float, default=1e-7, metavar="REL",
                    help="max allowed change of the gap solution: relative for "
                         "sigma and omega, ABSOLUTE for l and lbar (they are ~0 "
                         "or exactly 1). Default: %(default)g")
    ap.add_argument("--tol-pressure", type=float, default=1e-9, metavar="REL",
                    help="max allowed relative change of each pressure vs the "
                         "reference; also the tolerance of the internal "
                         "PionSigma_pressure vs Pion/Sigma_pressure consistency "
                         "check. Default: %(default)g")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "mps":
        print("note: MPS runs in float32; compare only against an MPS reference")

    ref = None
    if not args.update:
        if not os.path.exists(REF):
            sys.exit(f"No reference at {REF}; run with --update first.")
        with open(REF) as f:
            ref = json.load(f)

    t0 = time.perf_counter()
    results = {}
    worst = {"gap": 0.0, "pressure": 0.0}
    failures = []

    def rel(a, b):
        scale = max(abs(a), abs(b))
        return 0.0 if scale == 0 else abs(a - b) / scale

    for label, T, mu, aS, pol in CASES:
        _, x = mf.solve_point(T, mu, aS, aS, aS, gv=GV, gd=GD, polyakov=pol)
        x = [float(v) for v in x]
        # pressures always from the reference gap solution when comparing
        x_used = ref[label]["gap"] if ref else x
        pt = point_from_x(x_used, T, mu, aS, pol)
        if not pol:
            pt["polyakov"] = False   # explicit NJL path for the diquark
        P = pressures(pt, device)
        results[label] = {"gap": x, "pressure": P}

        if ref:
            for i, name in enumerate(("l", "lbar", "sigma", "omega")):
                r = rel(x[i], ref[label]["gap"][i])
                # Polyakov loops ~0 or exactly 1 in NJL: compare absolutely
                if name in ("l", "lbar"):
                    r = abs(x[i] - ref[label]["gap"][i])
                worst["gap"] = max(worst["gap"], r)
                if r > args.tol_gap:
                    failures.append(f"{label} gap {name}: {x[i]!r} vs "
                                    f"{ref[label]['gap'][i]!r} (rel {r:.1e})")
            for k, v in P.items():
                r = rel(v, ref[label]["pressure"][k])
                worst["pressure"] = max(worst["pressure"], r)
                if r > args.tol_pressure:
                    failures.append(f"{label} {k}: {v:.12e} vs "
                                    f"{ref[label]['pressure'][k]:.12e} (rel {r:.1e})")
        print(f"  {label} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    # internal consistency: combined pion/sigma == separate functions
    for label in results:
        P = results[label]["pressure"]
        for tag in ("s1_L0", "s1_L1", "s2_L0", "s2_L1"):
            for ch in ("pion", "sigma"):
                r = rel(P[f"PionSigma_{ch}_{tag}"], P[f"{ch.capitalize()}_{tag}"])
                if r > args.tol_pressure:
                    failures.append(f"{label} PionSigma vs separate {ch} {tag}: rel {r:.1e}")

    if args.update:
        with open(REF, "w") as f:
            json.dump({"settings": KW, **results}, f, indent=1)
        print(f"\nReference written: {REF}  ({time.perf_counter() - t0:.0f} s)")
        return

    print(f"\nWorst relative change: gap {worst['gap']:.1e} "
          f"(tol {args.tol_gap:.0e}), pressure {worst['pressure']:.1e} "
          f"(tol {args.tol_pressure:.0e})  [{time.perf_counter() - t0:.0f} s]")
    if failures:
        print("\nFAILED:")
        for line in failures:
            print("  " + line)
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
