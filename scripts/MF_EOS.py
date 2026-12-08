#!/usr/bin/env python
"""Mean-field NJL/PNJL thermodynamics (pressure, number and entropy density).

For every (T, mu) point the gap solution is taken from (or solved and appended
to) the gap cache of MeanField_Potential.py,
    Mean-Field Gap Equations/<model>/GapEquations_state<s>_Gv<gv>.csv,
then P = -Omega, n and s are computed and appended to
    MF_Thermodynamics/<model>/Raw/Thermodynamics_state<s>_Gv<gv>_T0<T0>.csv
(columns T, mu [MeV], P [MeV^4], n [MeV^3], s [MeV^3]; P is NOT vacuum-
subtracted). Points already in the thermodynamics CSV are not recomputed.
Run ``python MF_EOS.py --help`` for the scan modes and options.
"""

import os
import sys
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

# =============================================================
# IMPORT
# =============================================================

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import MeanField_Potential as MF



# =============================================================
# THERMODYNAMICS MANAGEMENT
# =============================================================

THERMO_COLUMNS = ["T", "mu", "P", "n", "s"]

HBARC = 197.3269804  # MeV fm
MEV4_TO_MEV_FM3 = 1.0 / HBARC**3  # MeV^4 -> MeV/fm^3


def get_thermo_csv_path(state, gv, T0, model):
    """Return the appropriate thermodynamics CSV path."""
    directory = os.path.join(HERE, "MF_Thermodynamics", model, "Raw")
    os.makedirs(directory, exist_ok=True)

    return os.path.join(
        directory,
        f"Thermodynamics_state{state}_Gv{gv:g}_T0{T0:g}.csv"
    )


def get_thermo_cache(state, gv, T0, model):
    """Load existing thermodynamics or initialize an empty cache."""
    path = get_thermo_csv_path(state, gv, T0, model)
    cache = MF.load_csv(path)

    print(f"\nTHERMODYNAMICS CACHE")
    print(f"File       : {path}")
    print(f"Exists     : {os.path.exists(path)}")
    print(f"Data points: {len(cache)}")

    return path, cache


def calculate_pressure(T, mu, point, state, gv, model):
    """Calculate pressure from the mean-field solution."""
    Lambda, Gs, m0 = MF.variable_map[str(state)]

    MF.Lamba_CutOff = Lambda
    MF.Gs = Gs
    MF.m0 = m0
    MF.Gv = gv * Gs

    MF.aS = state
    MF.aV = state
    MF.aD = state

    MF.DivergentCutOff = (
        Lambda if state == 0 else 20000.0
    )

    if model == "PNJL":
        x = np.array([
            point["l"], point["lbar"],
            point["sigma"], point["omega"]
        ], dtype=float)

        Omega = MF.Potential_PNJL(x, T, mu, T0=270.0)

    else:
        x = np.array([
            point["sigma"], point["omega"]
        ], dtype=float)

        Omega = MF.Potential_NJL(x, T, mu)

    return -Omega


def get_thermodynamics(T, mu, point, args, aS, cache, path):
    """
    Calculate P, n and s and save them to the thermodynamics CSV.
    """
    key = (round(T, 8), round(mu, 8))

    # CHECK EXISTING THERMODYNAMICS
    if key in cache:
        row = cache[key]

        P = float(row["P"])
        n = float(row["n"])
        s = float(row["s"])

        if np.all(np.isfinite([P, n, s])):
            return P, n, s, "OLD"

    # CALCULATE NEW THERMODYNAMICS
    x = np.array([
        point["l"], point["lbar"],
        point["sigma"], point["omega"]
    ], dtype=float)

    P = calculate_pressure(
        T, mu, point, aS, args.gv, args.model
    )

    if args.model == "PNJL":
        n = MF.Number_Density_PNJL(
            x, T, mu, T0=args.T0
        )
        s = MF.Entropy_Density_PNJL(
            x, T, mu, T0=args.T0
        )

    else:
        x = np.array([
            point["sigma"], point["omega"]
        ], dtype=float)

        n = MF.Number_Density_NJL(x, T, mu)
        s = MF.Entropy_Density_NJL(x, T, mu)

    if not np.all(np.isfinite([P, n, s])):
        raise FloatingPointError("Non-finite thermodynamic result.")

    row = {"T": T, "mu": mu, "P": P, "n": n, "s": s}

    MF.save_csv(path, row, THERMO_COLUMNS)
    cache[key] = {k: str(v) for k, v in row.items()}

    return P, n, s, "NEW"


# =============================================================
# SINGLE POINT CALCULATION
# =============================================================

def compute_point(T, mu, args, aS, aV, aD, polyakov,
                  gap_cache, thermo_cache,
                  gap_path, thermo_path, warm, counters):

    key = (round(T, 8), round(mu, 8))

    # FIRST: CHECK THERMODYNAMICS CACHE
    if key in thermo_cache:
        try:
            row = thermo_cache[key]
            P, n, s = float(row["P"]), float(row["n"]), float(row["s"])

            if np.all(np.isfinite([P, n, s])):
                counters["thermo_old"] += 1
                print(
                    f"Gap: NOT REQUIRED | Thermodynamics: OLD | "
                    f"P={P:.8e} | n={n:.8e} | s={s:.8e}",
                    flush=True
                )
                return P, n, s, warm

        except (ValueError, KeyError, TypeError):
            print("Invalid thermodynamics cache. Recalculating.")

    # SECOND: GET GAP SOLUTION
    try:
        point, warm, gap_status = MF.get_gap_solution(
            T, mu, args.gv, args.gd, aS, aV, aD, polyakov,
            gap_cache, gap_path, warm
        )

        counters["gap_old" if gap_status == "OLD" else "gap_new"] += 1

    except Exception as e:
        print(f"Gap: FAILED | {e}", flush=True)
        counters["failed"] += 1
        return np.nan, np.nan, np.nan, None

    # THIRD: GET THERMODYNAMICS
    try:
        P, n, s, thermo_status = get_thermodynamics(
            T, mu, point, args, aS, thermo_cache, thermo_path
        )

        counters["thermo_old" if thermo_status == "OLD" else "thermo_new"] += 1

        print(
            f"Gap: {gap_status} | Thermodynamics: {thermo_status} | "
            f"P={P:.8e} | n={n:.8e} | s={s:.8e}",
            flush=True
        )
        print(
            f"sigma={point['sigma']:.6f} | omega={point['omega']:.6f}",
            flush=True
        )

    except Exception as e:
        print(f"Gap: {gap_status} | Thermodynamics: FAILED | {e}", flush=True)
        counters["failed"] += 1
        return np.nan, np.nan, np.nan, warm

    return P, n, s, warm


# =============================================================
# PLOTTING
# =============================================================

def finish_ax(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)


def plot_1d(grid, pressure, density, entropy, xlabel, title_prefix,
            energy=None, pve_energy=None):
    quantities = [
        (pressure, r"$P$ [MeV$^4$]", "Pressure", "royalblue"),
        (density, r"$n$ [MeV$^3$]", "Number Density", "darkorange"),
        (entropy, r"$s$ [MeV$^3$]", "Entropy Density", "darkgreen")
    ]

    # Optional extra window (plot only, never saved to the CSV)
    if energy is not None:
        quantities.append(
            (energy, r"$\varepsilon$ [MeV$^4$]", "Energy Density", "crimson")
        )

    for data, ylabel, name, color in quantities:
        data = np.asarray(data, dtype=float)
        valid = np.isfinite(data)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(
            np.asarray(grid)[valid], data[valid],
            "o-", linewidth=2, markersize=3,
            color=color, label=name
        )
        finish_ax(ax, xlabel, ylabel, f"{title_prefix} | {name}")

    # Optional extra window: pressure vs energy density, in MeV/fm^3
    if pve_energy is not None:
        P_arr = np.asarray(pressure, dtype=float) * MEV4_TO_MEV_FM3
        e_arr = np.asarray(pve_energy, dtype=float) * MEV4_TO_MEV_FM3
        valid = np.isfinite(P_arr) & np.isfinite(e_arr)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(
            e_arr[valid], P_arr[valid],
            "o-", linewidth=2, markersize=3,
            color="purple", label=r"$P(\varepsilon)$"
        )
        finish_ax(
            ax, r"$\varepsilon$ [MeV/fm$^3$]", r"$P$ [MeV/fm$^3$]",
            f"{title_prefix} | Pressure vs Energy Density"
        )

    plt.show()


def plot_hot_all(curves, title_prefix):
    """
    All scaled quantities for all states in one plot.
    Colour = state, line style = quantity.

    curves: list of (state, T, (P-P0)/T^4, s/(4T^3), (eps-3(P-P0))/T^4)
    """
    from matplotlib.lines import Line2D

    quantities = [
        (2, "-", "o", r"$(P-P_0)/T^4$"),
        (3, "--", "s", r"$s/4T^3$"),
        (4, ":", "^", r"$(\varepsilon-3P)/T^4$"),
    ]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(10, 7))

    for k, curve in enumerate(curves):
        color = colors[k % len(colors)]
        T = curve[1]
        for index, ls, marker, _ in quantities:
            y = curve[index]
            valid = np.isfinite(y)
            ax.plot(
                T[valid], y[valid],
                linestyle=ls, marker=marker, linewidth=2, markersize=3,
                color=color
            )

    state_handles = [
        Line2D([], [], color=colors[k % len(colors)], linewidth=2,
               label=f"State {curve[0]}")
        for k, curve in enumerate(curves)
    ]
    quantity_handles = [
        Line2D([], [], color="black", linestyle=ls, marker=marker,
               linewidth=2, markersize=4, label=label)
        for _, ls, marker, label in quantities
    ]

    ax.set_xlabel(r"$T$ [MeV]")
    ax.set_ylabel("Scaled thermodynamics")
    ax.set_title(f"{title_prefix} | Scaled thermodynamics")
    ax.grid(alpha=0.3)

    state_legend = ax.legend(handles=state_handles, fontsize=8,
                             loc="upper left", title="State")
    ax.add_artist(state_legend)
    ax.legend(handles=quantity_handles, fontsize=9,
              loc="upper right", title="Quantity")

    plt.show()


# =============================================================
# SCAN COUNTERS
# =============================================================

def new_counters():
    return {
        "gap_old": 0,
        "gap_new": 0,
        "thermo_old": 0,
        "thermo_new": 0,
        "failed": 0
    }


# =============================================================
# CACHED POINTS ALONG A SCAN LINE
# =============================================================

def collect_cached_line(thermo_cache, grid, T_of, mu_of, tol=1e-6):
    """
    Return all cached points lying on the scanned line and inside the
    scanned range, sorted by the scan variable.

    Output: x, P, n, s, eps  (eps = -P + T*s + mu*n)
    """
    T_start, T_end = float(T_of(grid[0])), float(T_of(grid[-1]))
    mu_start = float(mu_of(grid[0]))

    scan_T = abs(T_end - T_start) > tol   # True: T varies, mu fixed
    fixed = mu_start if scan_T else T_start
    lo, hi = float(np.min(grid)), float(np.max(grid))

    rows = []

    for key, row in thermo_cache.items():
        try:
            T, mu = float(key[0]), float(key[1])
            P, n, s = float(row["P"]), float(row["n"]), float(row["s"])
        except (ValueError, KeyError, TypeError, IndexError):
            continue

        x, other = (T, mu) if scan_T else (mu, T)

        if abs(other - fixed) > tol:
            continue
        if x < lo - tol or x > hi + tol:
            continue
        if not np.all(np.isfinite([P, n, s])):
            continue

        rows.append((x, P, n, s, -P + T * s + mu * n))

    rows.sort(key=lambda r: r[0])

    if not rows:
        return tuple(np.array([]) for _ in range(5))

    return tuple(np.array(col) for col in zip(*rows))


# =============================================================
# 1D SCAN
# =============================================================

def run_1d_scan(args, grid, T_of, mu_of, xlabel, fixed_label,
                aS, aV, aD, polyakov,
                gap_cache, thermo_cache,
                gap_path, thermo_path, plot_energy=False):

    warm = None
    counters = new_counters()

    for i, value in enumerate(grid):
        T, mu = float(T_of(value)), float(mu_of(value))

        print(f"\n[{i+1}/{len(grid)}] T={T:.4f}, mu={mu:.4f}", flush=True)

        _, _, _, warm = compute_point(
            T, mu, args, aS, aV, aD, polyakov,
            gap_cache, thermo_cache,
            gap_path, thermo_path, warm, counters
        )

    # Plot every cached point on this line within the scanned range,
    # not only the points of the current grid.
    x_all, pressure, density, entropy, energy = collect_cached_line(
        thermo_cache, grid, T_of, mu_of
    )

    print(
        f"\nPlotting {len(x_all)} cached points "
        f"({len(grid)} in the current grid).",
        flush=True
    )

    title = (
        f"{args.model} | State={aS} | "
        rf"$G_v/G_s={args.gv:g}$ | {fixed_label}"
    )

    plot_1d(
        x_all, pressure, density, entropy, xlabel, title,
        energy=energy if plot_energy else None,
        pve_energy=energy if args.PvE else None
    )

    return counters


# =============================================================
# HOT SCAN OVER ALL STATES
# =============================================================

def run_hot_all(args, T_grid, polyakov):
    """
    mu = 0 temperature scan for every state in MF.variable_map with the
    same model and Gv/Gs, plotted together as (P-P0)/T^4, s/(4T^3) and the
    trace anomaly (eps - 3(P-P0))/T^4.

    P0 is the vacuum pressure, taken at T = args.Tvac, mu = 0, and eps is
    vacuum-subtracted the same way: eps = -(P - P0) + T*s at mu = 0.
    """
    totals = new_counters()
    curves = []

    for state in MF.variable_map.keys():
        aS = int(state)

        print("\n" + "=" * 65)
        print(f"STATE {aS}")
        print("=" * 65)

        gap_path, gap_cache = MF.get_gap_cache(aS, args.gv, args.model)
        thermo_path, thermo_cache = get_thermo_cache(
            aS, args.gv, args.T0, args.model
        )

        counters = new_counters()

        # Vacuum reference P0
        print(f"\n[vacuum] T={args.Tvac:.4f}, mu=0.0000", flush=True)
        P0, _, _, warm = compute_point(
            args.Tvac, 0.0, args, aS, aS, aS, polyakov,
            gap_cache, thermo_cache,
            gap_path, thermo_path, None, counters
        )

        for i, T in enumerate(T_grid):
            T = float(T)
            print(f"\n[{i+1}/{len(T_grid)}] T={T:.4f}, mu=0.0000", flush=True)

            _, _, _, warm = compute_point(
                T, 0.0, args, aS, aS, aS, polyakov,
                gap_cache, thermo_cache,
                gap_path, thermo_path, warm, counters
            )

        for key in totals:
            totals[key] += counters[key]

        if not np.isfinite(P0):
            print(f"State {aS}: vacuum pressure failed, state left out of the plot.")
            continue

        T_all, P, _, s, _ = collect_cached_line(
            thermo_cache, T_grid, lambda v: v, lambda v: 0.0
        )

        if len(T_all) == 0:
            print(f"State {aS}: no valid points, state left out of the plot.")
            continue

        dP = P - P0
        eps = -dP + T_all * s   # mu = 0, so no mu*n term
        trace = eps - 3.0 * dP  # trace anomaly, vacuum-subtracted

        curves.append((
            aS, T_all,
            dP / T_all**4,
            s / (4.0 * T_all**3),
            trace / T_all**4
        ))

        print(f"State {aS}: {len(T_all)} points, P0 = {P0:.8e} MeV^4")

    if not curves:
        print("\nNo state produced valid data. Nothing to plot.")
        return totals

    title = (
        f"{args.model} | All states | "
        rf"$G_v/G_s={args.gv:g}$ | $\mu=0$ MeV"
    )
    plot_hot_all(curves, title)

    return totals


# =============================================================
# CHI SCAN
# =============================================================

def run_chi_scan(args, T_grid, aS, aV, aD, polyakov,
                 gap_cache, thermo_cache,
                 gap_path, thermo_path):

    counters = new_counters()

    for i, T in enumerate(T_grid):
        T = float(T)
        mu_grid = np.linspace(0.0, T, args.nmuchi)
        warm = None

        print(
            f"\n[T {i+1}/{len(T_grid)}] T={T:.4f}, mu_max={T:.4f}",
            flush=True
        )

        for j, mu in enumerate(mu_grid):
            mu = float(mu)

            print(
                f"[mu {j+1}/{len(mu_grid)}] T={T:.4f}, mu={mu:.4f}",
                flush=True
            )

            _, _, _, warm = compute_point(
                T, mu, args, aS, aV, aD, polyakov,
                gap_cache, thermo_cache,
                gap_path, thermo_path, warm, counters
            )

    return counters




# =============================================================
# SETUP
# =============================================================

def setup(args):
    aS = int(args.state)

    gap_path, gap_cache = MF.get_gap_cache(
        aS, args.gv, args.model
    )

    thermo_path, thermo_cache = get_thermo_cache(
        aS, args.gv, args.T0, args.model
    )

    return gap_path, thermo_path, gap_cache, thermo_cache

# =============================================================
# MAIN
# =============================================================

def main():

    # =========================================================
    # ARGUMENT PARSER
    # =========================================================

    class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
        """Keep description/epilog layout; append defaults (except None/False)."""
        def _get_help_string(self, action):
            h = action.help or ""
            d = action.default
            if ("%(default)" not in h and d is not None and d is not False
                    and d is not argparse.SUPPRESS):
                h += " (default: %(default)s)"
            return h

    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        description="""\
Calculate and cache NJL/PNJL mean-field thermodynamics along a line in the
(T, mu) plane (T, mu in MeV), then plot P, n, s vs the scan variable.

Reads/appends the gap cache
  Mean-Field Gap Equations/<model>/GapEquations_state<s>_Gv<gv>.csv
and the thermodynamics cache
  MF_Thermodynamics/<model>/Raw/Thermodynamics_state<s>_Gv<gv>_T0<T0>.csv
  columns T, mu, P [MeV^4] (= -Omega, not vacuum-subtracted), n [MeV^3],
  s [MeV^3]. Cached points are reused, not recomputed.
The plots show every cached point on the scanned line inside the scanned
range (not only the current grid). P(eps) plots use MeV/fm^3.""",
        epilog="""\
examples:
  python MF_EOS.py --Hot --model PNJL --state 5 --gv 1e-6 --Tmin 10 --Tmax 300 --nT 291
  python MF_EOS.py --Hot --all --model NJL --gv 1 --Tmin 5 --Tmax 300 --nT 296
  python MF_EOS.py --Cold --model NJL --mumax 600 --nmu 601 --PvE
  python MF_EOS.py --chi --model PNJL --Tmin 100 --Tmax 250 --nT 151 --nmuchi 11""",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--Hot", action="store_true",
                      help="T scan at mu = 0 over --Tmin..--Tmax (--nT points, "
                           "--Taccuracy decimals)")
    mode.add_argument("--Cold", action="store_true",
                      help="mu scan at T = 1 MeV (cold proxy) over "
                           "--mumin..--mumax (--nmu points); also plots the "
                           "energy density eps = -P + T s + mu n")
    mode.add_argument("--Tscan", action="store_true",
                      help="T scan at fixed mu = --mufix over --Tmin..--Tmax")
    mode.add_argument("--muscan", action="store_true",
                      help="mu scan at fixed T = --Tfix over --mumin..--mumax")
    mode.add_argument("--chi", action="store_true",
                      help="fill the caches for susceptibility fits (MF_Chi.py): "
                           "for every T of the --Tmin..--Tmax grid, --nmuchi "
                           "points mu = 0..T (mu/T in [0, 1]). No plots")

    extra = parser.add_argument_group("extra plots")
    extra.add_argument(
        "--PvE", action="store_true",
        help="extra window: pressure vs energy density in MeV/fm^3 "
             "(eps = -P + T s + mu n, not vacuum-subtracted). With --Hot, "
             "--Cold, --Tscan or --muscan; not with --chi or --all")
    extra.add_argument(
        "--all", action="store_true",
        help="with --Hot only: run every state in variable_map with the same "
             "--model and --gv and plot (P-P0)/T^4, s/4T^3 and "
             "(eps-3(P-P0))/T^4 vs T in one figure (--state is ignored)")
    extra.add_argument(
        "--Tvac", type=float, default=1.0, metavar="MeV",
        help="temperature (mu = 0) of the vacuum reference pressure P0 for "
             "--all; must be > 0")

    phys = parser.add_argument_group("model and couplings")
    phys.add_argument("--model", choices=["NJL", "PNJL"], default="PNJL",
                      help="NJL, or PNJL with Polyakov loop")
    phys.add_argument("--state", choices=list(MF.variable_map.keys()), default="5",
                      help="parameter set (Lambda, Gs, m0) and form factor, "
                           "see MeanField_Potential.variable_map")
    phys.add_argument("--T0", type=float, default=270, metavar="MeV",
                      help="Polyakov-loop T0 (PNJL). Enters the thermo CSV "
                           "name and n, s; NOTE: the gap solution and P "
                           "always use T0 = 270")
    phys.add_argument("--gv", type=float, default=1.0, metavar="GV/GS",
                      help="vector coupling ratio Gv/Gs (in both cache names)")
    phys.add_argument("--gd", type=float, default=1.0, metavar="GD/GS",
                      help="diquark coupling ratio Gd/Gs; passed to the gap "
                           "solver, no effect on mean-field results")

    tgrid = parser.add_argument_group("temperature grid (MeV)")
    tgrid.add_argument("--Tmin", type=float, default=10,
                       help="first temperature, > 0 (--Hot/--Tscan/--chi)")
    tgrid.add_argument("--Tmax", type=float, default=500,
                       help="last temperature, > Tmin (--Hot/--Tscan/--chi)")
    tgrid.add_argument("--nT", type=int, default=100,
                       help="number of temperatures, >= 2 (linspace)")
    tgrid.add_argument("--Taccuracy", type=int, choices=[0, 1, 2], default=0,
                       help="decimals kept in the T grid (0 = integer MeV); "
                            "not applied to --Tfix")

    mgrid = parser.add_argument_group("chemical-potential grid (MeV)")
    mgrid.add_argument("--mumin", type=float, default=0,
                       help="first quark chemical potential, >= 0 "
                            "(--Cold/--muscan)")
    mgrid.add_argument("--mumax", type=float, default=500,
                       help="last chemical potential, > mumin (--Cold/--muscan)")
    mgrid.add_argument("--nmu", type=int, default=100,
                       help="number of mu values, >= 2 (--Cold/--muscan; "
                            "also checked >= 2 for --chi although unused there)")
    mgrid.add_argument("--nmuchi", type=int, default=10,
                       help="--chi: mu points per temperature, linspace(0, T)")

    fixed = parser.add_argument_group("fixed coordinates")
    fixed.add_argument("--Tfix", type=float, default=1, metavar="MeV",
                       help="temperature of --muscan (> 0, used as given)")
    fixed.add_argument("--mufix", type=float, default=0, metavar="MeV",
                       help="chemical potential of --Tscan")

    args = parser.parse_args()

    if args.PvE and args.chi:
        parser.error("--PvE cannot be used with --chi (no plots there).")
    if args.all and not args.Hot:
        parser.error("--all can only be used with --Hot.")
    if args.all and args.PvE:
        parser.error("--PvE cannot be used with --all.")
    if args.all and args.Tvac <= 0:
        parser.error("--Tvac must be positive.")

    # =========================================================
    # MODEL GLOBALS
    # =========================================================

    model = args.model
    aS = int(args.state)
    aV = aD = aS
    polyakov = model == "PNJL"

    # =========================================================
    # HOT SCAN OVER ALL STATES
    # =========================================================

    if args.all:
        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Invalid temperature grid for --Hot.")

        states = list(MF.variable_map.keys())

        print("\n" + "=" * 65)
        print("NJL / PNJL THERMODYNAMICS (ALL STATES)")
        print("=" * 65)
        print(f"Model                 : {model}")
        print(f"States                : {', '.join(states)}")
        print(f"Gv/Gs                 : {args.gv}")
        print(f"Gd/Gs                 : {args.gd}")
        print(f"T0                    : {args.T0}")
        print(f"T accuracy            : {args.Taccuracy}")
        print(f"Vacuum reference T    : {args.Tvac}")
        print("=" * 65)

        T_grid = MF.make_T_grid(args.Tmin, args.Tmax, args.nT, args.Taccuracy)
        counters = run_hot_all(args, T_grid, polyakov)

        print("\n" + "=" * 65)
        print("THERMODYNAMICS COMPLETED (ALL STATES)")
        print("=" * 65)
        print(f"Thermodynamics OLD : {counters['thermo_old']}")
        print(f"Thermodynamics NEW : {counters['thermo_new']}")
        print(f"Gap OLD            : {counters['gap_old']}")
        print(f"Gap NEW            : {counters['gap_new']}")
        print(f"Failed             : {counters['failed']}")
        print("=" * 65)
        return

    # =========================================================
    # INITIALIZE CACHES
    # =========================================================

    gap_path, thermo_path, gap_cache, thermo_cache = setup(args)

    print("\n" + "=" * 65)
    print("NJL / PNJL THERMODYNAMICS")
    print("=" * 65)
    print(f"Model                 : {model}")
    print(f"State                 : {aS}")
    print(f"Gv/Gs                 : {args.gv}")
    print(f"Gd/Gs                 : {args.gd}")
    print(f"T0                    : {args.T0}")
    print(f"T accuracy            : {args.Taccuracy}")
    print(f"Existing gap points   : {len(gap_cache)}")
    print(f"Existing thermo points: {len(thermo_cache)}")
    print(f"Gap file              : {gap_path}")
    print(f"Thermodynamics file   : {thermo_path}")
    print("=" * 65)

    # =========================================================
    # SHARED ARGUMENTS
    # =========================================================

    shared = dict(
        args=args, aS=aS, aV=aV, aD=aD, polyakov=polyakov,
        gap_cache=gap_cache, thermo_cache=thermo_cache,
        gap_path=gap_path, thermo_path=thermo_path
    )

    # =========================================================
    # SCAN DISPATCH
    # =========================================================

    if args.Hot:
        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Invalid temperature grid for --Hot.")

        T_grid = MF.make_T_grid(args.Tmin, args.Tmax, args.nT, args.Taccuracy)

        counters = run_1d_scan(
            grid=T_grid,
            T_of=lambda v: v, mu_of=lambda v: 0.0,
            xlabel=r"$T$ [MeV]", fixed_label=r"$\mu=0$ MeV",
            **shared
        )

    elif args.Cold:
        if args.nmu < 2 or args.mumin < 0 or args.mumax <= args.mumin:
            parser.error("Invalid chemical-potential grid for --Cold.")

        mu_grid = np.linspace(args.mumin, args.mumax, args.nmu)

        counters = run_1d_scan(
            grid=mu_grid,
            T_of=lambda v: 1.0, mu_of=lambda v: v,
            xlabel=r"$\mu$ [MeV]", fixed_label=r"$T=1$ MeV",
            plot_energy=True,
            **shared
        )

    elif args.Tscan:
        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Invalid temperature grid for --Tscan.")

        T_grid = MF.make_T_grid(args.Tmin, args.Tmax, args.nT, args.Taccuracy)

        counters = run_1d_scan(
            grid=T_grid,
            T_of=lambda v: v, mu_of=lambda v: args.mufix,
            xlabel=r"$T$ [MeV]", fixed_label=rf"$\mu={args.mufix}$ MeV",
            **shared
        )

    elif args.muscan:
        if args.nmu < 2 or args.mumin < 0 or args.mumax <= args.mumin:
            parser.error("Invalid chemical-potential grid for --muscan.")
        if args.Tfix <= 0:
            parser.error("--Tfix must be positive for --muscan.")

        mu_grid = np.linspace(args.mumin, args.mumax, args.nmu)

        counters = run_1d_scan(
            grid=mu_grid,
            T_of=lambda v: args.Tfix, mu_of=lambda v: v,
            xlabel=r"$\mu$ [MeV]", fixed_label=rf"$T={args.Tfix}$ MeV",
            **shared
        )

    elif args.chi:
        if args.nT < 2 or args.Tmin <= 0 or args.Tmax <= args.Tmin:
            parser.error("Invalid temperature grid for --chi.")
        if args.nmu < 2:
            parser.error("Invalid mu grid for --chi.")

        T_grid = MF.make_T_grid(args.Tmin, args.Tmax, args.nT, args.Taccuracy)

        counters = run_chi_scan(
            T_grid=T_grid,
            **shared
        )

    # =========================================================
    # SUMMARY
    # =========================================================

    print("\n" + "=" * 65)
    print("THERMODYNAMICS COMPLETED")
    print("=" * 65)
    print(f"Thermodynamics OLD : {counters['thermo_old']}")
    print(f"Thermodynamics NEW : {counters['thermo_new']}")
    print(f"Gap OLD            : {counters['gap_old']}")
    print(f"Gap NEW            : {counters['gap_new']}")
    print(f"Failed             : {counters['failed']}")
    print("-" * 65)
    print(f"Gap CSV            : {gap_path}")
    print(f"Thermodynamics CSV : {thermo_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()