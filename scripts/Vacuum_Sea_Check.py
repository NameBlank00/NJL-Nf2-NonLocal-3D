#!/usr/bin/env python
"""Vacuum Sea Check: the T = 0, finite-mu fluctuation pressure and its total-momentum cutoff.

The fluctuation pressure uses the Bose weight
    w(z) = sgn(z) / (exp(|z|/T) - 1) = n_B(z) + theta(-z),
i.e. the "vacuum sea" piece -theta(-z) of n_B is dropped (Fluc-Pressure.py).
At T -> 0 that weight vanishes, so everything the fluctuations contribute at
T = 0 lives in the dropped piece:

    P_sea(mu; Q) = -d/(4 pi^3) int_0^Q dq q^2 int dz delta(z, q; mu) theta(-z)

(same normalisation and degeneracies as torch_thermo_diquark: pion 3,
sigma 1, diquark 6; z = omega for mesons, z = omega - 2 mu for the diquark).
The physical, vacuum-subtracted quantity is

    dP_sea(mu; Q) = P_sea(mu; Q) - P_sea(0; Q),

shown for several total-momentum cutoffs Q = c * Lambda. If dP_sea converges
as Q grows the T = 0 sea is finite; if it keeps growing it diverges. It is
compared with the quark mean-field pressure P_q(mu) - P_q(0) at T = 1 MeV
(MF_Thermodynamics/NJL/Raw).

NJL only (T = 0: the Polyakov loop is irrelevant for the sea; PNJL at T -> 0
would confine). T = 1 MeV stands in for T = 0. Gap solutions (T = 1 MeV, every
mu of the grid) come from the NJL gap CSV
    Mean-Field Gap Equations/NJL/GapEquations_state<s>_Gv<gv>.csv
and missing ones are solved and APPENDED to it. The diquark coupling is fixed
at Gd/Gs = 1 (no option). delta is the FFT-KK phase shift on the full deposit
grid |z| <= 13000 MeV (no 6500 window, so the q > 6 GeV branches are not cut
off); Landau-cut terms are not included. The quark curve needs
MF_Thermodynamics/NJL/Raw/Thermodynamics_state<s>_Gv<gv>_T0270.csv with T = 1
rows at the same mu values (otherwise it is NaN / not drawn).

Output, per state (pressures in MeV/fm^3), in "Vacuum Sea Check/":
    VacuumSea_NJL_state<s>_Gv<gv>.csv   columns mu, dP_quark, then
                                        dP_<Channel>_s<scheme>_Q<c>L per cut
    VacuumSea_NJL_state<s>_Gv<gv>.png   (only with --save-plot) rows: dP_sea(mu) per cut with the quark
                                        dP; dP_sea(mu_max) and P_sea(0) vs Q;
                                        dP_sea/dq at mu_max vs q
One plot window per state is opened at the end unless --no-show.

Examples:
    python Vacuum_Sea_Check.py                         # state 5, all channels, schemes 1 and 2
    python Vacuum_Sea_Check.py --states 2 3 5 6 --cuts 1 2 4 6 8
    python Vacuum_Sea_Check.py --channels Diquark --dmu 10 --no-show
    python Vacuum_Sea_Check.py --gv 1e-6 --schemes 2 --mumax 400 --device cpu
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import MeanField_Potential as MF
import MF_EOS
from TorchDeltaCalculator import (TorchPionCalculator, TorchSigmaCalculator,
                                  TorchDiquarkCalculator_NJL, gauss_legendre)

HBARC3 = 197.3269804**3          # MeV^4 -> MeV/fm^3
T_ZERO = 1.0

CHANNELS = {   # name: (calculator, degeneracy)
    "Pion": (TorchPionCalculator, 3),
    "Sigma": (TorchSigmaCalculator, 1),
    "Diquark": (TorchDiquarkCalculator_NJL, 6),
}


def gap_points(state, gv, mus):
    path, cache = MF.get_gap_cache(state=state, gv=gv, model="NJL")
    pts, warm = [], None
    for mu in mus:
        p, warm, _ = MF.get_gap_solution(T=T_ZERO, mu=float(mu), gv=gv, gd=1.0,
                                         aS=state, aV=state, aD=state, polyakov=False,
                                         cache=cache, path=path, warm=warm)
        pts.append(p)
    return pts


def q_grid(Lam, cuts, n_gl, device):
    """Gauss-Legendre panels of width Lambda/2 (plus every cut as an edge)."""
    cmax = max(cuts)
    edges = np.unique(np.round(np.concatenate([np.arange(0.0, cmax + 1e-9, 0.5), cuts]), 10))
    q, w = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        x, y = gauss_legendre(a * Lam, b * Lam, n_gl, device, torch.float64)
        q.append(x.cpu().numpy())
        w.append(y.cpu().numpy())
    return np.concatenate(q), np.concatenate(w)


def sea_integrand(point, name, scheme, q, device, N_p, N_k, dz, q_chunk=32):
    """S(q) = int dz delta(z, q) theta(-z) (trapezoid, half weight at z = 0)."""
    cls, _ = CHANNELS[name]
    calc = cls(device=device, N_p=N_p, N_k=N_k, dz_deposit=dz, scheme=scheme,
               include_diag=False, include_mixed=True, **point)
    z = calc.z_deposit
    ws = torch.where(z < 0, calc.dz, 0.0) + torch.where(z.abs() < 1e-9, 0.5 * calc.dz, 0.0)
    out = []
    with torch.inference_mode():
        for i in range(0, len(q), q_chunk):
            _, delta = calc.phase_shift_deposit_grid(q[i:i + q_chunk])
            delta = torch.where(delta.abs() > 1e3, torch.zeros_like(delta), delta)
            out.append((delta * ws[None, :]).sum(dim=1).cpu().numpy())
            del delta
    del calc
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.concatenate(out)


def quark_dP(state, gv, mus):
    """Quark MF pressure P(T=1, mu) - P(T=1, 0) in MeV/fm^3 (NaN where missing)."""
    path = MF_EOS.get_thermo_csv_path(state, gv, 270.0, "NJL")
    if not os.path.exists(path):
        return np.full(len(mus), np.nan)
    d = np.genfromtxt(path, delimiter=",", names=True)
    sel = np.isclose(d["T"], T_ZERO)
    tab = dict(zip(np.round(d["mu"][sel], 6), d["P"][sel]))
    if 0.0 not in tab:
        return np.full(len(mus), np.nan)
    return np.array([(tab.get(round(float(m), 6), np.nan) - tab[0.0]) / HBARC3 for m in mus])


def main():
    class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                         argparse.RawDescriptionHelpFormatter):
        """Show defaults and keep the description/epilog line breaks."""

    desc, examples = __doc__.split("\nExamples:\n")
    ap = argparse.ArgumentParser(formatter_class=_HelpFormatter, description=desc,
                                 epilog="examples:\n" + examples)
    g_phys = ap.add_argument_group("physics selection")
    g_phys.add_argument("--states", type=int, nargs="+", default=[5], metavar="STATE",
                        help="parameter sets (Lambda, Gs, m0) of "
                             "MeanField_Potential.variable_map, also the form-factor "
                             "mode: 0, 2, 3, 4, 5, 6; one CSV/PNG/window per state")
    g_phys.add_argument("--channels", nargs="+", default=list(CHANNELS),
                        choices=list(CHANNELS),
                        help="channels (degeneracy: Pion 3, Sigma 1, Diquark 6)")
    g_phys.add_argument("--schemes", type=int, nargs="+", default=[1, 2], choices=[1, 2],
                        help="vertex weight: 1 = F(|p|) F(|p-P|), 2 = F(|p-P/2|)^2 "
                             "(plotted dashed / solid)")
    g_phys.add_argument("--gv", type=float, default=1.0, metavar="GV/GS",
                        help="vector coupling ratio Gv/Gs; selects the NJL gap CSV and "
                             "the quark thermodynamics CSV, enters the output names")

    g_grid = ap.add_argument_group("mu grid and momentum cutoffs")
    g_grid.add_argument("--mumax", type=int, default=500, metavar="MeV",
                        help="largest quark chemical potential mu in MeV (included "
                             "if it lies on the --dmu step)")
    g_grid.add_argument("--dmu", type=int, default=25, metavar="MeV",
                        help="mu step in MeV; the grid always starts at mu = 0, "
                             "which is subtracted (dP = P(mu) - P(0))")
    g_grid.add_argument("--cuts", type=float, nargs="+", default=[1, 2, 3, 4, 6, 8],
                        metavar="C",
                        help="total-momentum cutoffs Q = C * Lambda (C > 0); the "
                             "q-grid extends to the largest C")
    g_grid.add_argument("--n_gl", type=int, default=12,
                        help="Gauss-Legendre nodes per q-panel of width Lambda/2 "
                             "(every cut is also a panel edge)")

    g_num = ap.add_argument_group("phase-shift numerics (defaults = Fluc-Pressure.py)")
    g_num.add_argument("--N_p", type=int, default=584,
                       help="quadrature nodes in the loop momentum |p|")
    g_num.add_argument("--N_k", type=int, default=90,
                       help="quadrature nodes in the angle cos(p, q)")
    g_num.add_argument("--dz", type=float, default=0.5, metavar="MeV",
                       help="energy bin width of the deposit / Kramers-Kronig grid")
    g_num.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                       help="torch device (cuda, cpu, mps; mps runs in float32); the "
                            "default is cuda if available, else cpu")
    g_num.add_argument("--no-show", action="store_true",
                       help="do not open plot windows (Agg backend); the CSVs "
                            "are still written")
    g_num.add_argument("--save-plot", action="store_true",
                       help="also save each state's figure as PNG in "
                            "'Vacuum Sea Check/' (default: only show it)")
    args = ap.parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cuts = np.array(sorted(args.cuts), float)
    mus = np.arange(0, args.mumax + 1, args.dmu, dtype=int)
    outdir = os.path.join(HERE, "Vacuum Sea Check")
    os.makedirs(outdir, exist_ok=True)
    schemes = sorted(args.schemes, reverse=True)
    styles = {2: "-", 1: "--"}
    cmap = plt.get_cmap("viridis")
    ccol = {c: cmap(i / max(len(cuts) - 1, 1)) for i, c in enumerate(cuts)}

    for state in args.states:
        print(f"\n===== state {state}, Gv {args.gv:g} =====", flush=True)
        pts = gap_points(state, args.gv, mus)
        Lam = pts[0]["Lambda"]
        q, wq = q_grid(Lam, cuts, args.n_gl, args.device)
        Pq = quark_dP(state, args.gv, mus)

        # S[scheme][name]: (N_mu, N_q);  dP[scheme][name]: (N_mu, N_cut)
        S, dP, Pvac = {}, {}, {}
        for scheme in schemes:
            S[scheme], dP[scheme], Pvac[scheme] = {}, {}, {}
            for name in args.channels:
                d = CHANNELS[name][1]
                Smu = np.array([sea_integrand(p, name, scheme, q, args.device,
                                              args.N_p, args.N_k, args.dz) for p in pts])
                S[scheme][name] = Smu
                # P_sea(mu; Q) for every cut, MeV/fm^3
                P = np.stack([-d / (4 * np.pi**3) * ((q <= c * Lam + 1e-9) * wq * q**2 * Smu).sum(1)
                              for c in cuts], axis=1) / HBARC3
                Pvac[scheme][name] = P[0]
                dP[scheme][name] = P - P[0]
                print(f"  scheme {scheme} {name:8s} dP_sea(mu={mus[-1]}) for Q/Lambda = "
                      + "  ".join(f"{c:g}: {v:.4g}" for c, v in zip(cuts, dP[scheme][name][-1]))
                      + "   [MeV/fm^3]", flush=True)

        # ---------- CSV ----------
        cols, data = ["mu", "dP_quark"], [mus.astype(float), Pq]
        for scheme in schemes:
            for name in args.channels:
                for j, c in enumerate(cuts):
                    cols.append(f"dP_{name}_s{scheme}_Q{c:g}L")
                    data.append(dP[scheme][name][:, j])
        tag = f"NJL_state{state}_Gv{args.gv:g}"
        csv = os.path.join(outdir, f"VacuumSea_{tag}.csv")
        np.savetxt(csv, np.column_stack(data), delimiter=",", header=",".join(cols),
                   comments="", fmt="%.10g")
        print(f"Saved {csv}")

        # ---------- plot ----------
        from matplotlib.lines import Line2D
        nc = len(args.channels)
        fig, axes = plt.subplots(3, nc, figsize=(5.2 * nc, 12), squeeze=False)
        for k, name in enumerate(args.channels):
            a0, a1, a2 = axes[:, k]
            # row 1: dP_sea(mu) per cut, plus the quark pressure
            for scheme in schemes:
                for j, c in enumerate(cuts):
                    a0.plot(mus, dP[scheme][name][:, j], ls=styles[scheme], color=ccol[c])
            a0.plot(mus, Pq, color="k", lw=2)
            a0.set_xlabel(r"$\mu$ [MeV]")
            a0.set_title(name)
            # row 2: convergence in Q at the largest mu, and the vacuum sea itself
            for scheme in schemes:
                a1.plot(cuts, dP[scheme][name][-1], ls=styles[scheme], marker="o",
                        color="C3", label=fr"$\Delta P_{{sea}}(\mu={mus[-1]})$, scheme {scheme}")
                a1.plot(cuts, Pvac[scheme][name], ls=styles[scheme], marker="s",
                        color="C0", label=fr"$P_{{sea}}(\mu=0)$, scheme {scheme}")
            a1.set_xlabel(r"$Q/\Lambda$")
            a1.set_yscale("symlog", linthresh=1.0)
            a1.legend(fontsize=7)
            # row 3: integrand of dP_sea at the largest mu vs q
            for scheme in schemes:
                d = CHANNELS[name][1]
                integ = -d / (4 * np.pi**3) * q**2 * (S[scheme][name][-1] - S[scheme][name][0]) / HBARC3
                a2.plot(q / Lam, integ, ls=styles[scheme], color="C3", label=f"scheme {scheme}")
            a2.axhline(0, color="k", lw=0.6)
            a2.set_xlabel(r"$q/\Lambda$")
            a2.legend(fontsize=8)
            for a in (a0, a1, a2):
                a.grid(alpha=0.3)
        axes[0, 0].set_ylabel(r"$\Delta P(\mu) = P(\mu)-P(0)$  [MeV/fm$^3$]")
        axes[1, 0].set_ylabel(r"pressure at cutoff $Q$  [MeV/fm$^3$]")
        axes[2, 0].set_ylabel(r"$dP_{sea}/dq$ at $\mu_{max}$  [MeV/fm$^3$ / MeV]")
        handles = [Line2D([], [], color=ccol[c], label=fr"$Q = {c:g}\,\Lambda$") for c in cuts]
        handles += [Line2D([], [], color="k", ls=styles[s], label=f"scheme {s}") for s in schemes]
        handles.append(Line2D([], [], color="k", lw=2, label="quarks (MF)"))
        axes[0, -1].legend(handles=handles, fontsize=8)
        fig.suptitle(fr"Vacuum sea at $T\to0$: NJL state {state}, $G_V/G_S={args.gv:g}$, "
                     fr"$\Lambda={Lam:.0f}$ MeV  (scheme 2 solid, scheme 1 dashed)")
        try:
            fig.canvas.manager.set_window_title(f"Vacuum Sea Check state {state}")
        except AttributeError:
            pass
        fig.tight_layout()
        png = os.path.join(outdir, f"VacuumSea_{tag}.png")
        if args.save_plot:
            fig.savefig(png, dpi=150)
            print(f"Saved {png}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
