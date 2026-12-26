#!/usr/bin/env python
"""Recompute saved PNJL fluctuation pressures with the Phi/Phibar fix.

The fix (2026-12-21) makes the fluctuation code use the same Polyakov-loop
convention as MeanField_Potential: quarks carry Phi = l, antiquarks Phibar.
Before it, the meson occupations and the diquark quark legs / Bose factor used
the swapped (antiquark) weighting. At mu = 0 (l = lbar) nothing changes.

For each selected old CSV
    Fluc Pressure (Pre-PhiFix)/PNJL/<Channel>/Pressure_scheme<s>_state<n>_Gv<gv>_Gd<gd>.csv
the same (T, mu) points with T <= --Tmax (or nearest to --Tlist) are written to
    Fluc Pressure (PhiFix)/PNJL/<Channel>/<same file name>
mu = 0 rows are copied unchanged from the old file; mu > 0 rows are
recomputed with the current (fixed) code, same numerics as Fluc-Pressure.py
(N_p=584, N_k=90, dz=0.5, gap solutions from the PNJL gap CSV). The old files
are only read. Resumable: points already in the new CSV are skipped.

Pion and Sigma are computed together (PionSigma_pressure) on the union of their
T grids; each channel file gets only its own points.

Examples:
    python PhiFix_Rerun.py --states 5 6 2
    python PhiFix_Rerun.py --states 5 --Tmax 300 --Landau
    python PhiFix_Rerun.py --states 2 3 5 6 --Tlist 50 100 150 200 250 300 350 400 450 500
    python PhiFix_Rerun.py --states 5 6 2 3 --Tmin 261 --Tmax 500 --Tstep 20
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import MeanField_Potential as MF  # noqa: E402
import torch_thermo_diquark as thermo  # noqa: E402

KW = dict(device="cuda" if torch.cuda.is_available() else "cpu",
          N_p=584, N_k=90, dz_deposit=0.5)
HEADER = "# N_p=584, N_k=90, dz_deposit=0.5\nT,mu,P\n"


def name(prefix, scheme, state, gv, gd):
    return f"{prefix}_scheme{scheme}_state{state}_Gv{gv:g}_Gd{gd:g}.csv"


def exists(ch, fname):
    return os.path.exists(os.path.join(HERE, "Fluc Pressure (Pre-PhiFix)", "PNJL", ch, fname))


def read_tmp(path):
    """(T, mu, P) frame; tolerates a missing 'T,mu,P' header line."""
    d = pd.read_csv(path, comment="#")
    if "T" not in d.columns:
        d = pd.read_csv(path, comment="#", header=None, names=["T", "mu", "P"])
    return d


def old_points(ch, fname, Tmax, Tlist=None, Tmin=0.0):
    """Old rows with T <= Tmax, or (with Tlist) at the saved T nearest to each
    target that has a full mu grid (>= 10 mu points)."""
    d = read_tmp(os.path.join(HERE, "Fluc Pressure (Pre-PhiFix)", "PNJL", ch, fname))
    if Tlist is None:
        return d[(d["T"] >= Tmin) & (d["T"] <= Tmax)].reset_index(drop=True)
    counts = d.groupby("T").size()
    full = np.array([t for t, n in counts.items() if n >= 10 and Tmin <= t <= Tmax])
    if full.size == 0:
        return d.iloc[0:0]
    pick = sorted({int(full[np.argmin(np.abs(full - t))]) for t in Tlist})
    return d[d["T"].isin(pick)].reset_index(drop=True)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    d = read_tmp(path)
    return {(int(t), round(float(m), 6)) for t, m in zip(d["T"], d["mu"])}


def append(path, T, mu, P):
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write(HEADER)
        f.write(f"{T:.0f},{mu:.10g},{P:.10e}\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\nExamples:\n")[0],
        epilog="examples:\n" + __doc__.split("\nExamples:\n")[1],
        formatter_class=type("F", (argparse.ArgumentDefaultsHelpFormatter,
                                   argparse.RawDescriptionHelpFormatter), {}))
    ap.add_argument("--states", type=int, nargs="+", default=[5], help="parameter sets")
    ap.add_argument("--scheme", type=int, default=2, choices=[1, 2], help="vertex scheme")
    ap.add_argument("--gv", type=float, default=1e-6, help="Gv/Gs")
    ap.add_argument("--gd", type=float, default=1.0, help="Gd/Gs")
    ap.add_argument("--Landau", action="store_true",
                    help="redo the PressureWithLandau files instead of Pressure")
    ap.add_argument("--Tmin", type=float, default=0.0, metavar="MeV",
                    help="only old points with T >= Tmin")
    ap.add_argument("--Tmax", type=float, default=200.0, metavar="MeV",
                    help="only old points with T <= Tmax")
    ap.add_argument("--Tstep", type=float, default=None, metavar="MeV",
                    help="sparse grid: only the saved T nearest to each multiple of Tstep "
                         "in [Tmin, Tmax] (e.g. --Tmin 261 --Tmax 500 --Tstep 20)")
    ap.add_argument("--Tlist", type=float, nargs="+", default=None, metavar="MeV",
                    help="instead of T <= Tmax: target temperatures; per channel the "
                         "nearest saved T with a full mu grid is used")
    ap.add_argument("--budget", type=float, default=None, metavar="MIN",
                    help="stop cleanly after this many minutes (finished points are "
                         "kept; rerun the same command to continue)")
    ap.add_argument("--channels", nargs="+", default=["PionSigma", "Diquark"],
                    choices=["PionSigma", "Diquark"], help="what to recompute")
    args = ap.parse_args()
    if args.Tstep:
        lo = np.ceil(args.Tmin / args.Tstep) * args.Tstep
        args.Tlist = list(np.arange(lo, args.Tmax + 1e-9, args.Tstep))

    prefix = "PressureWithLandau" if args.Landau else "Pressure"
    outroot = os.path.join(HERE, "Fluc Pressure (PhiFix)", "PNJL")
    t_start = time.perf_counter()

    out_of_time = False
    for state in args.states:
        if out_of_time:
            break
        fname = name(prefix, args.scheme, state, args.gv, args.gd)
        path, cache = MF.get_gap_cache(state=state, gv=args.gv, model="PNJL")

        def gap(T, mu):
            pt, _, _ = MF.get_gap_solution(
                T=float(T), mu=float(mu), aS=state, aV=state, aD=state,
                gv=args.gv, gd=args.gd, polyakov=True, cache=cache, path=path)
            return pt

        jobs = []   # (channels in this job, {ch: old df})
        if "PionSigma" in args.channels:
            olds_ps = {c: old_points(c, fname, args.Tmax, args.Tlist, args.Tmin)
                       for c in ("Pion", "Sigma") if exists(c, fname)}
            if olds_ps:
                jobs.append(("PionSigma", olds_ps))
        if "Diquark" in args.channels:
            if exists("Diquark", fname):
                jobs.append(("Diquark", {"Diquark": old_points("Diquark", fname, args.Tmax, args.Tlist, args.Tmin)}))

        for job, olds in jobs:
            if out_of_time:
                break
            out = {}
            for ch, d in olds.items():
                os.makedirs(os.path.join(outroot, ch), exist_ok=True)
                out[ch] = os.path.join(outroot, ch, fname)
                have = done_keys(out[ch])
                for T, mu, P in zip(d["T"], d["mu"], d["P"]):   # copy mu = 0
                    if mu == 0.0 and (int(T), 0.0) not in have:
                        append(out[ch], T, 0.0, P)
            # union of mu > 0 points still to do
            todo = {}
            for ch, d in olds.items():
                have = done_keys(out[ch])
                for T, mu in zip(d["T"], d["mu"]):
                    k = (int(T), round(float(mu), 6))
                    if mu > 0.0 and k not in have:
                        todo.setdefault((int(T), float(mu)), []).append(ch)
            print(f"state {state} {job}: {len(todo)} points to compute", flush=True)
            t0 = time.perf_counter()
            for i, ((T, mu), chs) in enumerate(sorted(todo.items())):
                if args.budget and time.perf_counter() - t_start > 60 * args.budget:
                    out_of_time = True
                    print(f"  time budget reached after {i}/{len(todo)} points", flush=True)
                    break
                pt = gap(T, mu)
                if job == "PionSigma":
                    P_pi, P_sig = thermo.PionSigma_pressure(
                        pt, Landau=args.Landau, scheme=args.scheme, **KW)
                    vals = {"Pion": P_pi, "Sigma": P_sig}
                else:
                    f = thermo.diquark_pressure if args.scheme == 2 else thermo.diquark_pressure_schemeI
                    vals = {"Diquark": f(pt, Landau=args.Landau, **KW)}
                for ch in chs:
                    append(out[ch], T, mu, float(np.real(vals[ch])))
                if (i + 1) % 50 == 0 or i + 1 == len(todo):
                    el = time.perf_counter() - t0
                    print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min "
                          f"(total {(time.perf_counter() - t_start) / 60:.1f} min)", flush=True)
            for ch in olds:   # sort the file by (T, mu)
                d = read_tmp(out[ch]).sort_values(["T", "mu"])
                with open(out[ch], "w") as fh:
                    fh.write(HEADER.split("\n")[0] + "\n")
                    d.to_csv(fh, index=False, float_format="%.10g")
                print(f"  wrote {out[ch]} ({len(d)} rows)", flush=True)
    print(f"done in {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
