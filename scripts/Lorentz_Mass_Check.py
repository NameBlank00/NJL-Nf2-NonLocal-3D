#!/usr/bin/env python
"""Lorentz Mass Check: is the non-local NJL dispersion relation Lorentz invariant?

In vacuum (T, mu) = (0, 0) a Lorentz-invariant bound state satisfies
    omega(q)^2 = q^2 + m^2,     m = omega(0),
so the ratio
    R(q) = omega(q)^2 / (q^2 + omega(0)^2)
is exactly 1. The 3-momentum form factors of the non-local model break boost
invariance, so R(q) != 1 measures that breaking.

omega(q) is the mass-pole condition used everywhere in the pressure code,
    1/(2G) - Re Pi(omega, q) = 0,
with G = Gs for the pion and sigma and Gd for the diquark. Re Pi is the
FFT Kramers-Kronig transform of Im Pi on the calculators' deposit grid,
exactly as in phase_shift_deposit_grid (the same calculators and settings as
Fluc-Pressure.py: N_p=584, N_k=90, dz=0.5).

Variants (--schemes), quark legs p and p - P in every case:
    1     F(|p|) F(|p-P|)                                  (production scheme 1)
    2     F(|p-P/2|)^2                                     (production scheme 2)
    1R    scheme 1, 3D reduction: F(x_1) F(x_2) with x_1^2 = |p|^2 - q0^2,
          x_2^2 = |p-P|^2 - q0^2, q0 = (E_p - E_{p-P})/2 (on-shell relative energy)
    2R    scheme 2, 3D reduction: F(x)^2 with x^2 = |p-P/2|^2 - q0^2
The reduced vertices follow the earlier "Lorentz Fix I/II" calculators, but
with the momentum-dependent quark mass M(p) = m0 + sigma G(p) of the
production code.
x^2 may be negative; F is evaluated at x^2 directly (the earlier code used a
complex sqrt, which gives the same real value for these form factors).

All parameters (Lambda, Gs, Gd, m0) and the gap solution (sigma) are the same
for every variant; nothing is refitted. At q = 0, q0 = 0, so 1R/2R equal 1/2
exactly and omega(0) is unchanged.

Only NJL is used: in vacuum the Polyakov loop drops out (l = lbar = 1 gives
the same occupations). T = 1 MeV stands in for T = 0 (the calculators divide
by T; thermal factors are ~exp(-M/T) ~ 1e-140). Its gap solution is read
from the NJL gap CSV (no new rows are written unless that point is missing).

If the pole lies above the q-qbar threshold (Im Pi != 0, e.g. the sigma),
the zero of the real part is reported and drawn with open markers.

Output, in "Lorentz Mass Check/" (<ch> = concatenated channel names, or
"All" when all three are chosen; <v> = concatenated variants, e.g. 121R2R):
    LorentzMassCheck_NJL_<ch>_state<s>_schemes<v>_Gd<gd>.csv   one per state:
        q, then omega_<Ch>_s<v> [MeV], R_<Ch>_s<v>, aboveThr_<Ch>_s<v> (0/1)
    LorentzMassCheck_NJL_<ch>_schemes<v>_states<s...>_Gd<gd>.png   only with --save-plot
One window: one panel per scheme family (1, 2) and channel (default: pion
only, --channels to add sigma/diquark); all states in each panel, colour =
state, solid = original scheme, dashed = 3D reduction. --gv is not in the
file names (it does not matter at mu = 0).

Examples:
    python Lorentz_Mass_Check.py                       # states 2 3 5 6, all four variants, pion
    python Lorentz_Mass_Check.py --schemes 1 2         # production schemes only
    python Lorentz_Mass_Check.py --states 5 --schemes 2 2R --dq 10
    python Lorentz_Mass_Check.py --channels Pion Sigma Diquark --save-plot --no-show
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
from TorchDeltaCalculator import (TorchPionCalculator, TorchSigmaCalculator,
                                  TorchDiquarkCalculator_NJL, form_factor,
                                  _meson_cells_from_kin)

CHANNELS = {   # name: (calculator, coupling key, label)
    "Pion": (TorchPionCalculator, "Gs", r"$\pi$"),
    "Sigma": (TorchSigmaCalculator, "Gs", r"$\sigma$"),
    "Diquark": (TorchDiquarkCalculator_NJL, "Gd", r"$D$"),
}

VARIANTS = ["1", "2", "1R", "2R"]
VARIANT_LABEL = {
    "1": "scheme 1", "2": "scheme 2",
    "1R": "scheme 1 + 3D red.", "2R": "scheme 2 + 3D red.",
}
VARIANT_STYLE = {   # (colour, line style)
    "1": ("tab:orange", "-"), "1R": ("tab:orange", "--"),
    "2": ("tab:green", "-"), "2R": ("tab:green", "--"),
}


def ff_x2(a, x2, Lam):
    """Form factor at x^2 (x^2 may be negative): F as a function of x^2."""
    a = int(a)
    if a == 0:
        return torch.ones_like(x2)
    if a == 1:
        return (x2 <= Lam * Lam).to(x2.dtype)
    if a == 6:
        return torch.exp(-x2 / (Lam * Lam))
    half = {2: 10, 3: 5, 4: 3, 5: 2}[a]
    return 1.0 / (1.0 + (x2 / (Lam * Lam)) ** half)


class _ReducedMixin:
    """3D-reduced vertex for quark legs p, p - P (production quark mass M(p)).

    Same occupations, deposit and KK as the production calculators; only the
    kinematics dict differs. Always eager (the compiled kernels use the
    production kinematics)."""
    base_scheme = 2

    def _kinematics(self, P):
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]
        Lam = self.Lambda
        arg_p = p**2
        arg_pq = p**2 + P**2 - 2 * p * P * k
        q_p, q_pq = torch.sqrt(arg_p), torch.sqrt(arg_pq)
        m_p = self.m0 + self.sigma * form_factor(self.a_S, q_p, Lam)
        m_pq = self.m0 + self.sigma * form_factor(self.a_S, q_pq, Lam)
        mu_p = self.mu - self.omega * form_factor(self.a_V, q_p, Lam)
        mu_pq = self.mu - self.omega * form_factor(self.a_V, q_pq, Lam)
        E_p = torch.sqrt(arg_p + m_p**2)
        E_pq = torch.sqrt(arg_pq + m_pq**2)
        pp, mm, EE = p**2 - p * P * k, m_p * m_pq, E_p * E_pq

        q0sq = (0.5 * (E_p - E_pq))**2
        a_ff = self._a_vertex()
        if self.base_scheme == 1:
            FF = ff_x2(a_ff, arg_p - q0sq, Lam) * ff_x2(a_ff, arg_pq - q0sq, Lam)
        else:
            FF = ff_x2(a_ff, p**2 + 0.25 * P**2 - p * P * k - q0sq, Lam)**2

        quad = (self._prefactor * (p**2 / np.pi**2) * FF
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])
        kin = {'E_p': E_p, 'E_pq': E_pq, 'mu_p': mu_p, 'mu_pq': mu_pq,
               'geom_pion': (pp + mm) / EE, 'geom_sigma': (pp - mm) / EE,
               'quad': quad}
        kin['term_geom'] = kin['geom_' + (self._fused_channel or 'pion')]
        return kin

    def _meson_cells(self, P, channels):
        s_ = self._scalars()
        static = (self.l == 0.0 and self.lbar == 0.0, bool(self.include_diag),
                  bool(self.include_mixed), tuple(channels), self.n_bins)
        key = tuple(P.tolist())
        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key
        return _meson_cells_from_kin(self._kin_cache, s_, *static)


def make_calculator(cls, variant):
    """Production calculator for '1'/'2', reduced subclass otherwise."""
    if variant in ("1", "2"):
        return cls, int(variant)
    is_diquark = issubclass(cls, TorchDiquarkCalculator_NJL)
    attrs = dict(
        base_scheme=int(variant[0]),
        _prefactor=1.0 if is_diquark else 1.5,   # diquark p^2/pi^2, mesons 3/2 p^2/pi^2
        _a_vertex=(lambda self: self.a_D) if is_diquark else (lambda self: self.a_S),
    )
    sub = type(f"{cls.__name__}_{variant}", (_ReducedMixin, cls), attrs)
    return sub, int(variant[0])


def vacuum_point(state, gv, gd):
    """NJL gap solution at T = 1 MeV, mu = 0 (vacuum proxy)."""
    path, cache = MF.get_gap_cache(state=state, gv=gv, model="NJL")
    point, _, status = MF.get_gap_solution(
        T=1.0, mu=0.0, gv=gv, gd=gd, aS=state, aV=state, aD=state,
        polyakov=False, cache=cache, path=path)
    print(f"Gap solution ({status}): sigma = {point['sigma']:.6f} MeV, "
          f"m0 = {point['m0']:.6f} MeV, Gs = {point['Gs']:.6g}, Gd = {point['Gd']:.6g}")
    return point


def re_im_pi(calc, q):
    """(z, Re Pi, Im Pi) on the deposit grid for momenta q: (N_q, n_bins)."""
    z, im = calc.im_pi_deposit_grid(q)
    _, fft_pv = calc._kernel_ffts()
    re = []
    for i in range(0, im.shape[0], calc.P_chunk_size):
        im_f = torch.fft.rfft(im[i:i + calc.P_chunk_size], n=calc.n_fft, dim=1)
        re.append(-torch.fft.irfft(im_f * fft_pv, n=calc.n_fft, dim=1)
                  [:, :calc.n_bins] * calc.dz / np.pi)
    return z, torch.cat(re), im


def find_pole(z, D, im, zmin, zmax, im_tol):
    """First zero of D(z) in (zmin, zmax) by linear interpolation.
    Returns (omega, above_threshold)."""
    m = (z > zmin) & (z < zmax)
    z, D, im = z[m], D[m], im[m]
    s = np.nonzero(D[:-1] * D[1:] <= 0.0)[0]
    if len(s) == 0:
        return np.nan, False
    i = s[0]
    w = z[i] - D[i] * (z[i + 1] - z[i]) / (D[i + 1] - D[i]) if D[i + 1] != D[i] else z[i]
    return float(w), bool(abs(im[i]) > im_tol or abs(im[i + 1]) > im_tol)


def run(point, variant, q_values, device, N_p, N_k, dz, zmax, channels=None):
    """omega(q) per channel for one variant (original couplings)."""
    out = {}
    for name, (base_cls, gkey, _) in CHANNELS.items():
        if channels is not None and name not in channels:
            continue
        cls, scheme = make_calculator(base_cls, variant)
        calc = cls(device=device, N_p=N_p, N_k=N_k, dz_deposit=dz,
                   scheme=scheme, include_diag=False, include_mixed=True, **point)
        with torch.inference_mode():
            z, re, im = re_im_pi(calc, q_values)
        z = z.cpu().numpy()
        re = re.cpu().numpy()
        im = im.cpu().numpy()
        inv2G = 1.0 / (2.0 * point[gkey])
        im_tol = 1e-6 * np.abs(im).max()
        omega = np.full(len(q_values), np.nan)
        above = np.zeros(len(q_values), bool)
        for j in range(len(q_values)):
            omega[j], above[j] = find_pole(z, inv2G - re[j], im[j], dz, zmax, im_tol)
        out[name] = (omega, above)
        del calc, re, im
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  {variant:4s} {name:8s} omega(0) = {omega[0]:9.3f} MeV"
              f"{'  (above threshold: zero of Re part)' if above[0] else ''}",
              flush=True)
    return out


def main():
    class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                         argparse.RawDescriptionHelpFormatter):
        """Show defaults and keep the description/epilog line breaks."""

    desc, examples = __doc__.split("\nExamples:\n")
    ap = argparse.ArgumentParser(formatter_class=_HelpFormatter, description=desc,
                                 epilog="examples:\n" + examples)
    g_phys = ap.add_argument_group("physics selection")
    g_phys.add_argument("--states", type=int, nargs="+", default=[2, 3, 5, 6],
                        metavar="STATE",
                        help="parameter sets (Lambda, Gs, m0) of "
                             "MeanField_Potential.variable_map, also the form-factor "
                             "mode: 0, 2, 3, 4, 5, 6 (one colour per state)")
    g_phys.add_argument("--schemes", nargs="+", default=VARIANTS, choices=VARIANTS,
                        help="vertex variants: 1, 2 = production schemes "
                             "(F(|p|)F(|p-P|), F(|p-P/2|)^2); 1R, 2R = the same "
                             "with the 3D reduction (leg momentum^2 - q0^2 in F)")
    g_phys.add_argument("--channels", nargs="+", default=["Pion"], choices=list(CHANNELS),
                        help="channels to compute and plot; pole condition "
                             "1/(2G) = Re Pi with G = Gs (Pion, Sigma) or Gd (Diquark)")
    g_phys.add_argument("--gv", type=float, default=1.0, metavar="GV/GS",
                        help="vector coupling ratio Gv/Gs; only selects the NJL gap "
                             "CSV (omega = 0 at mu = 0, so no effect on the result)")
    g_phys.add_argument("--gd", type=float, default=1.0, metavar="GD/GS",
                        help="diquark coupling ratio Gd/Gs; only affects the "
                             "Diquark channel, but always enters the output names")

    g_grid = ap.add_argument_group("momentum grid and pole search")
    g_grid.add_argument("--qmax", type=float, default=1000.0, metavar="MeV",
                        help="largest total momentum q in MeV (grid q = 0, dq, ..., "
                             "<= qmax)")
    g_grid.add_argument("--dq", type=float, default=20.0, metavar="MeV",
                        help="q step in MeV")
    g_grid.add_argument("--zmax", type=float, default=3000.0, metavar="MeV",
                        help="pole energies are searched in (dz, zmax) MeV; the first "
                             "sign change of 1/(2G) - Re Pi is taken (NaN if none)")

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
                       help="do not open the plot window (Agg backend); the CSVs "
                            "are still written")
    g_num.add_argument("--save-plot", action="store_true",
                       help="also save the figure as PNG in 'Lorentz Mass Check/' "
                            "(default: only show it)")
    args = ap.parse_args()

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.arange(0.0, args.qmax + 0.5 * args.dq, args.dq)
    q = q[q <= args.qmax]

    outdir = os.path.join(HERE, "Lorentz Mass Check")
    os.makedirs(outdir, exist_ok=True)

    variants = [v for v in VARIANTS if v in args.schemes]
    channels = [c for c in CHANNELS if c in args.channels]
    ch_tag = "".join(channels) if len(channels) < len(CHANNELS) else "All"

    # results[state][variant][channel] = (omega, above)
    results = {}
    for state in args.states:
        print(f"\n===== state {state} =====")
        point = vacuum_point(state, args.gv, args.gd)
        res = {v: run(point, v, q, args.device, args.N_p, args.N_k,
                      args.dz, args.zmax, args.channels) for v in variants}
        results[state] = res

        cols, data = ["q"], [q]
        for v in variants:
            for name, (omega, above) in res[v].items():
                cols += [f"omega_{name}_s{v}", f"R_{name}_s{v}", f"aboveThr_{name}_s{v}"]
                data += [omega, omega**2 / (q**2 + omega[0]**2), above.astype(float)]
        tag = "".join(variants)
        csv = os.path.join(outdir, f"LorentzMassCheck_NJL_{ch_tag}_state{state}_schemes{tag}"
                                   f"_Gd{args.gd:g}.csv")
        np.savetxt(csv, np.column_stack(data), delimiter=",",
                   header=",".join(cols), comments="", fmt="%.10g")
        print(f"Saved {csv}")

    from matplotlib.lines import Line2D
    families = [f for f in ("1", "2") if any(v[0] == f for v in variants)]
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {st: cyc[i % len(cyc)] for i, st in enumerate(dict.fromkeys(args.states))}
    styles = {"": "-", "R": "--"}       # original solid, 3D reduction dashed
    fig, axes = plt.subplots(len(channels), len(families),
                             figsize=(6.5 * len(families), 4.8 * len(channels) + 1.0),
                             squeeze=False)
    for r, name in enumerate(channels):
        lab = CHANNELS[name][2][1:-1]
        for c, fam in enumerate(families):
            ax = axes[r, c]
            for state in args.states:
                col = colors[state]
                for v in (fam, fam + "R"):
                    if v not in variants:
                        continue
                    omega, above = results[state][v][name]
                    R = omega**2 / (q**2 + omega[0]**2)
                    ax.plot(q, R, color=col, ls=styles[v[1:]], lw=1.6)
                    if above.any():
                        ax.plot(q[above], R[above], "o", mfc="none", color=col, ms=3)
            ax.axhline(1.0, color="0.6", lw=0.8, ls=":", zorder=0)
            ax.set_title(f"{name}, scheme {fam}", fontsize=11)
            ax.set_xlim(0, args.qmax)
            ax.grid(alpha=0.3)
            ax.set_xlabel(r"$q$ [MeV]")
            if c == 0:
                ax.set_ylabel(r"$\omega^2(q)\,/\,(q^2 + \omega^2(0))$")
    # one shared legend below the panels: colour = state (rest mass per channel),
    # line style = original / 3D reduction
    vref = next(v for v in VARIANTS if v in variants)
    handles = []
    for st in args.states:
        masses = ", ".join(fr"$m_{{{CHANNELS[n][2][1:-1]}}}(0)$ = "
                           fr"{results[st][vref][n][0][0]:.1f}" for n in channels)
        handles.append(Line2D([], [], color=colors[st], lw=2,
                              label=f"state {st}: {masses} MeV"))
    handles += [Line2D([], [], color="k", ls="-", label="original scheme"),
                Line2D([], [], color="k", ls="--", label="3D reduction")]
    if any(results[st][v][n][1].any() for st in args.states for v in variants
           for n in channels):
        handles.append(Line2D([], [], color="k", ls="none", marker="o", mfc="none",
                              ms=4, label=r"above $q\bar q$ threshold"))
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)),
               fontsize=9, frameon=False)
    fig.suptitle(r"Lorentz mass check, NJL, $T=\mu=0$: original vs 3D reduction")
    try:
        fig.canvas.manager.set_window_title("Lorentz Mass Check")
    except AttributeError:
        pass
    fig.tight_layout(rect=(0, 0.06 + 0.04 / len(channels), 1, 1))
    states_tag = "".join(str(s) for s in args.states)
    png = os.path.join(outdir, f"LorentzMassCheck_NJL_{ch_tag}_schemes{''.join(variants)}"
                               f"_states{states_tag}_Gd{args.gd:g}.png")
    if args.save_plot:
        fig.savefig(png, dpi=170)
        print(f"Saved {png}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
