#!/usr/bin/env python
"""Compare chi_n(T) before and after the Phi/Phibar fix (PNJL fluctuations).

Reads, for every file present in
    Fluc Pressure/PNJL/<Channel>/<name>.csv          (new, corrected)
the old file of the same name in Fluc Pressure (Pre-PhiFix)/PNJL/<Channel>/ restricted to
the same (T, mu) points, and fits both exactly like Chi_Fit_Fluc.py: at each T
    P/T^4 = chi_0 + sum_{n=2,4,6,8} chi_n x^n / n!,   x = mu/T,
with chi_0 fixed to the mu = 0 value and Gaussian weights exp(-(x/w)^2).

Writes into Fluc Pressure (PhiFix)/:
    PhiFix_chi_comparison_w<w>[_Gv<gv>][_scheme1][_Landau].csv   channel, file, T, chi2/chi4 old and new,
                                     relative change of chi2
    PhiFix_chi_comparison_w<w>.png   only with --save-plot: chi2/T^2-style
                                     panels per channel, old dashed, new solid

Examples:
    python PhiFix_Compare.py
    python PhiFix_Compare.py --w 5 --save-plot --no-show     # widest weight (slider max)
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "Fluc Pressure", "PNJL")
OLD = os.path.join(HERE, "Fluc Pressure (Pre-PhiFix)", "PNJL")
ORDERS = [2, 4, 6, 8]



def read_tmp(path):
    """(T, mu, P) frame; tolerates a missing 'T,mu,P' header line."""
    d = pd.read_csv(path, comment="#")
    if "T" not in d.columns:
        d = pd.read_csv(path, comment="#", header=None, names=["T", "mu", "P"])
    return d

def chis(d, w):
    """{T: {n: chi_n}} from a (T, mu, P) frame."""
    out = {}
    for T, g in d.groupby("T"):
        x = (g["mu"] / T).to_numpy()
        y = (g["P"] / T**4).to_numpy()
        if len(x) < 5 or not np.any(np.isclose(x, 0.0)):
            continue
        y0 = y[np.argmin(np.abs(x))]
        sw = np.sqrt(np.exp(-(x / w) ** 2))
        A = np.column_stack([x**n for n in ORDERS]) * sw[:, None]
        c, *_ = np.linalg.lstsq(A, (y - y0) * sw, rcond=None)
        out[int(T)] = {n: math.factorial(n) * cn for n, cn in zip(ORDERS, c)}
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\nExamples:\n")[0],
        epilog="examples:\n" + __doc__.split("\nExamples:\n")[1],
        formatter_class=type("F", (argparse.ArgumentDefaultsHelpFormatter,
                                   argparse.RawDescriptionHelpFormatter), {}))
    ap.add_argument("--w", type=float, default=0.3, help="Gaussian weight scale in mu/T")
    ap.add_argument("--gv", default="1e-06",
                    help="only files with this Gv/Gs tag (as in the file name); 'all' for every file")
    ap.add_argument("--scheme", default="2", choices=["1", "2", "all"],
                    help="only files of this vertex scheme (default 2)")
    ap.add_argument("--Landau", action="store_true",
                    help="compare the PressureWithLandau files instead of the plain ones")
    ap.add_argument("--save-plot", action="store_true", help="also save the PNG")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    args = ap.parse_args()

    rows = []
    for new_path in sorted(glob.glob(os.path.join(NEW, "*", "*.csv"))):
        ch = os.path.basename(os.path.dirname(new_path))
        fname = os.path.basename(new_path)
        if args.gv != "all" and f"_Gv{args.gv}_" not in fname:
            continue
        if args.scheme != "all" and f"_scheme{args.scheme}_" not in fname:
            continue
        if fname.startswith("PressureWithLandau") != args.Landau:
            continue
        new = read_tmp(new_path)
        old = read_tmp(os.path.join(OLD, ch, fname))
        key = lambda d: list(zip(d["T"].astype(int), d["mu"].round(6)))
        old = old[pd.Series(key(old)).isin(set(key(new))).to_numpy()]
        c_old, c_new = chis(old, args.w), chis(new, args.w)
        for T in sorted(set(c_old) & set(c_new)):
            r = {"channel": ch, "file": fname, "T": T}
            for n in (2, 4):
                r[f"chi{n}_old"], r[f"chi{n}_new"] = c_old[T][n], c_new[T][n]
            r["rel_change_chi2"] = (r["chi2_new"] - r["chi2_old"]) / abs(r["chi2_old"]) \
                if r["chi2_old"] != 0 else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    out_csv = os.path.join(HERE, "Fluc Pressure (PhiFix)", f"PhiFix_chi_comparison_w{args.w:g}"
                           + ("" if args.gv == "1e-06" else f"_Gv{args.gv}")
                           + ("" if args.scheme == "2" else f"_scheme{args.scheme}")
                           + ("_Landau" if args.Landau else "") + ".csv")
    df.to_csv(out_csv, index=False, float_format="%.6e")
    print(f"Saved {out_csv}")

    # summary: |chi_n new - old| relative to the largest |chi_n| of that file
    # (point-wise relative changes blow up where chi_n crosses zero)
    bands = [(0, 120), (120, 200), (200, 1e9)]
    print(f"\nmax |d chi_n| / max_T |chi_n|  (w = {args.w:g})")
    print(f"{'channel':8s} {'st/Gv':9s} {'n':2s} " + "  ".join(f"T in [{a:g},{b if b < 1e8 else 'max'}]" for a, b in bands))
    for (ch, f), g in df.groupby(["channel", "file"]):
        st = f.split("_state")[1].split("_")[0] + "/" + f.split("_Gv")[1].split("_")[0]
        for n in (2, 4):
            scale = max(g[f"chi{n}_new"].abs().max(), g[f"chi{n}_old"].abs().max())
            cells = []
            for a, b in bands:
                h = g[(g["T"] >= a) & (g["T"] < b)] if b < 1e8 else g[g["T"] >= a]
                h = h[(h["T"] > a) | (a == 0)] if a == 200 else h
                d = (h[f"chi{n}_new"] - h[f"chi{n}_old"]).abs().max() / scale if len(h) and scale > 0 else np.nan
                cells.append(f"{100 * d:12.1f}%" if np.isfinite(d) else f"{'n/a':>13s}")
            print(f"{ch:8s} {st:9s} {n:<2d} " + "  ".join(cells))

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chans = [c for c in ("Pion", "Sigma", "Diquark") if c in set(df["channel"])]
    fig, axes = plt.subplots(2, len(chans), figsize=(5.2 * len(chans), 7.5), squeeze=False)
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, ch in enumerate(chans):
        g_ch = df[df["channel"] == ch]
        for k, (f, g) in enumerate(g_ch.groupby("file")):
            st = f.split("_state")[1].split("_")[0]
            c = cyc[int(st) % len(cyc)]   # fixed colour per state across panels
            for i, n in enumerate((2, 4)):
                axes[i, j].plot(g["T"], g[f"chi{n}_new"], "-o", ms=2.5, color=c, label=f"state {st} fixed")
                axes[i, j].plot(g["T"], g[f"chi{n}_old"], "--s", ms=2.5, mfc="none", color=c, label=f"state {st} old")
        axes[0, j].set_title(ch)
        for i, n in enumerate((2, 4)):
            axes[i, j].set_ylabel(rf"$\chi_{n}$ (of $P/T^4$)")
            axes[i, j].set_xlabel("T [MeV]")
            axes[i, j].grid(alpha=0.3)
        axes[0, j].legend(fontsize=7)
    setting = (f"scheme {args.scheme}, Gv = {args.gv}, "
               f"Landau {'on' if args.Landau else 'off'}")
    fig.suptitle(rf"PNJL fluctuation susceptibilities before (dashed) / after (solid) "
                 rf"the $\Phi/\bar\Phi$ fix; weight w = {args.w:g}" + "\n" + setting)
    fig.tight_layout()
    if args.save_plot:
        png = out_csv.replace(".csv", ".png")
        fig.savefig(png, dpi=150)
        print(f"Saved {png}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
