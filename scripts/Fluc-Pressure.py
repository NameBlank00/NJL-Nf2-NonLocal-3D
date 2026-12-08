#!/usr/bin/env python

import os
import sys
import time
import argparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import MeanField_Potential as nl
import torch_thermo_diquark as thermo


# ============================================================
# ARGUMENTS
# ============================================================

class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                     argparse.RawDescriptionHelpFormatter):
    """Show defaults and keep the description/epilog line breaks."""


ap = argparse.ArgumentParser(
    formatter_class=_HelpFormatter,
    description="""\
Fluctuation (beyond-mean-field) pressure of one channel of the non-local
2-colour (P)NJL model on a (T, mu) grid, appended to a resumable CSV.

For every T in [--Tmin, --Tmax] (step --dT) and mu = f*T with
f = 0, 1/9, ..., 1 (10 values, fixed), the script
  1. takes the mean-field gap solution (sigma, omega[, l, lbar]) from the
     gap cache, solving and appending it if missing (warm-started along mu);
     it aborts if the gap residual is >= MeanField_Potential.SOLVER_TOL;
  2. computes P = d/(4 pi^3) int dq q^2 int dz delta(z, q) w(z), with the
     phase shift delta from the FFT Kramers-Kronig on the 0.5-MeV deposit
     grid (N_p=584, N_k=90) and w = n_B + theta(-z) (vacuum sea dropped).
Points already in the pressure CSV are skipped, so reruns only add new
(T, mu). Degeneracies: pion 3, sigma 1, diquark 6. P in MeV^4.

Input / cache (read and appended):
  Mean-Field Gap Equations/<NJL|PNJL>/GapEquations_state<aS>_Gv<gv>.csv
Output (relative to this script):
  Fluc Pressure/<NJL|PNJL>/<Channel>/<Prefix>_scheme<s>_state<aS>_Gv<gv>_Gd<gd>.csv
      Prefix = PressureWithLandau (with --Landau) or Pressure;
      first line '# N_p=..., N_k=..., dz_deposit=...', then columns T,mu,P
  3D plots of P and P/T^4 over all points in the CSV are shown at the end;
  with --save-plot they are also written (overwritten) to
  Fluc Pressure/<NJL|PNJL>/<Channel>/pressure_3D.png, pressure_normalized_3D.png
If an existing CSV was made with a different N_p/N_k/dz_deposit, you are
asked interactively to confirm before data are mixed.""",
    epilog="""\
examples:
  python Fluc-Pressure.py --Diquark --aS 5 --gv 1 --gd 1
  python Fluc-Pressure.py --PionSigma --no-polyakov --scheme 1 --gv 1e-6
  python Fluc-Pressure.py --Pion --Landau --aS 2 --Tmin 100 --Tmax 300 --dT 5""",
)

g_ch = ap.add_argument_group(
    "channel (choose at most one; default --Diquark)")
g_ch.add_argument("--Sigma", action="store_true",
                  help="sigma (scalar-isoscalar) meson pressure")
g_ch.add_argument("--Pion", action="store_true",
                  help="pion meson pressure")
g_ch.add_argument("--Diquark", action="store_true",
                  help="scalar diquark pressure (also used when no channel "
                       "flag is given; the only channel where --gd matters)")
g_ch.add_argument("--PionSigma", action="store_true",
                  help="pion and sigma together in one pass (shared kinematics, "
                       "same result as --Pion and --Sigma separately); writes "
                       "the usual Pion/ and Sigma/ CSVs and plots")

g_mod = ap.add_argument_group("model and parameters")
g_mod.add_argument("--no-polyakov", action="store_true",
                   help="plain NJL (l = lbar = 1, NJL gap equations, output "
                        "under NJL/); default is PNJL (T0 = 270 MeV)")
g_mod.add_argument("--scheme", type=int, choices=[1, 2], default=2,
                   help="vertex form-factor weight: 1 = F(|p|) F(|p-P|), "
                        "2 = F(|p-P/2|)^2")
g_mod.add_argument("--aS", type=int, default=5, metavar="STATE",
                   help="parameter set (Lambda, Gs, m0) from "
                        "MeanField_Potential.variable_map and form-factor mode "
                        "(used for aS = aV = aD): 0 (F = 1, q-integral cut at Lambda), "
                        "2/3/4/5 (Lorentzian 1/(1+(p/Lambda)^n), n = 20/10/6/4), "
                        "6 (Gaussian)")
g_mod.add_argument("--gv", type=float, default=1, metavar="GV/GS",
                   help="vector coupling as a ratio Gv/Gs; enters the gap "
                        "equations (gap-cache file) and the output name")
g_mod.add_argument("--gd", type=float, default=1, metavar="GD/GS",
                   help="diquark coupling as a ratio Gd/Gs; only changes the "
                        "diquark pressure, but always appears in the output name")
g_mod.add_argument("--Landau", action="store_true",
                   help="also include the Landau-cut (scattering, 'diag') terms "
                        "of Im Pi; output prefix PressureWithLandau instead of "
                        "Pressure")

g_T = ap.add_argument_group(
    "temperature grid (integer MeV; mu/T = 0, 1/9, ..., 1 at each T)")
g_T.add_argument("--Tmin", type=int, default=10, metavar="MeV",
                 help="lowest T in MeV")
g_T.add_argument("--Tmax", type=int, default=500, metavar="MeV",
                 help="highest T in MeV (included if on the step; "
                      "must be >= --Tmin)")
g_T.add_argument("--dT", type=int, default=10, metavar="MeV",
                 help="T step in MeV (> 0); points already in the CSV are "
                      "skipped, so a finer step only adds the new T")

g_out = ap.add_argument_group("output")
g_out.add_argument("--save-plot", action="store_true",
                   help="also save the 3D pressure plots as PNG in the channel "
                        "folder (default: only show them; the CSV is always written)")

args = ap.parse_args()
if args.dT <= 0 or args.Tmax < args.Tmin:
    ap.error("need --dT > 0 and --Tmax >= --Tmin")

aS, gv, gd = args.aS, args.gv, args.gd

POLYAKOV = not args.no_polyakov
LANDAU = args.Landau

MODEL = "PNJL" if POLYAKOV else "NJL"

selected = [
    n for n in ["Sigma", "Pion", "Diquark", "PionSigma"]
    if getattr(args, n)
]

if len(selected) > 1:
    ap.error("Choose only one pressure type")

PRESSURE = selected[0] if selected else "Diquark"

# Output channels: each gets its own folder/CSV exactly as a single run would.
CHANNELS = ["Pion", "Sigma"] if PRESSURE == "PionSigma" else [PRESSURE]


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

MU_FRAC = np.linspace(0, 1, 10)
TRANGE = np.arange(args.Tmin, args.Tmax + 1, args.dT, dtype=int)   # default 10, 20, ..., 500 MeV

DIQ_KW = dict(
    device=DEVICE,
    N_p=584,
    N_k=90,
    dz_deposit=0.5
)

SCHEME = args.scheme

PRESSURE_SUFFIX = f"scheme{SCHEME}"

if PRESSURE == "PionSigma":

    def compute_pressures(point):
        """{channel: pressure} for every channel of this run."""
        P_pi, P_sig = thermo.PionSigma_pressure(
            point, Landau=LANDAU, scheme=SCHEME, **DIQ_KW
        )
        return {"Pion": P_pi, "Sigma": P_sig}

else:

    pressure_function = {
        1: {
            "Sigma": thermo.Sigma_pressure_schemeI,
            "Pion": thermo.Pion_pressure_schemeI,
            "Diquark": thermo.diquark_pressure_schemeI,
        },
        2: {
            "Sigma": thermo.Sigma_pressure,
            "Pion": thermo.Pion_pressure,
            "Diquark": thermo.diquark_pressure,
        },
    }[SCHEME][PRESSURE]

    def compute_pressures(point):
        """{channel: pressure} for every channel of this run."""
        return {
            PRESSURE: pressure_function(
                point, Landau=LANDAU, **DIQ_KW
            ).real
        }


# ============================================================
# DIRECTORIES AND FILE PATHS
# ============================================================

pressure_state = f"state{aS:g}_Gv{gv:g}_Gd{gd:g}"

pressure_prefix = (
    "PressureWithLandau" if LANDAU else "Pressure"
)

OUT = {}
csv_path = {}

for ch in CHANNELS:

    OUT[ch] = os.path.join(
        HERE,
        "Fluc Pressure",
        "PNJL" if POLYAKOV else "NJL",
        ch
    )

    os.makedirs(OUT[ch], exist_ok=True)

    csv_path[ch] = os.path.join(
        OUT[ch],
        f"{pressure_prefix}_{PRESSURE_SUFFIX}_{pressure_state}.csv"
    )


# ============================================================
# GAP EQUATION CACHE
# ============================================================

gap_path, gap_cache = nl.get_gap_cache(
    state=aS,
    gv=gv,
    model=MODEL,
)


# ============================================================
# PRESSURE METADATA
# ============================================================

CURRENT_CONFIG = {
    "N_p": DIQ_KW["N_p"],
    "N_k": DIQ_KW["N_k"],
    "dz_deposit": DIQ_KW["dz_deposit"]
}


def format_config(config):
    return ", ".join(
        f"{k}={v}" for k, v in config.items()
    )


def parse_config(text):
    try:
        return {
            k.strip(): float(v.strip())
            for k, v in (
                item.split("=") for item in text.split(",")
            )
        }
    except ValueError:
        raise RuntimeError(
            f"Invalid pressure metadata:\n{text}"
        )


def check_pressure_metadata(path):

    if not os.path.exists(path):
        return

    with open(path, "r") as f:
        lines = f.readlines()

    metadata_lines = [
        line for line in lines
        if line.startswith("#")
    ]

    if not metadata_lines:

        print(
            f"\nNo metadata found in {os.path.basename(path)}."
        )
        print("Adding current pressure configuration.")

        lines.insert(
            0,
            "# " + format_config(CURRENT_CONFIG) + "\n"
        )

        with open(path, "w") as f:
            f.writelines(lines)

        return

    recorded = [
        parse_config(
            line.strip().lstrip("#").strip()
        )
        for line in metadata_lines
    ]

    if any(config == CURRENT_CONFIG for config in recorded):
        return

    print("\n" + "=" * 60)
    print("WARNING: PRESSURE CONFIGURATION DIFFERENCE")
    print("=" * 60)

    print(f"\nFile: {os.path.basename(path)}")
    print("\nExisting configurations:")

    for i, config in enumerate(recorded, 1):
        print(f"  {i}. {format_config(config)}")

    print("\nCurrent configuration:")
    print(f"  {format_config(CURRENT_CONFIG)}")

    print("\nWARNING: Pressure data from different numerical")
    print("integration configurations may be combined.")

    answer = input(
        "\nDo you acknowledge and accept this difference? [yes/no]: "
    ).strip().lower()

    if answer != "yes":
        raise RuntimeError(
            "Pressure configuration difference not acknowledged. "
            "Calculation aborted."
        )

    print("\nDifference acknowledged. Continuing.")
    print("Existing metadata and numerical data unchanged.")


# ============================================================
# CREATE PRESSURE CSV
# ============================================================

for ch in CHANNELS:

    if not os.path.exists(csv_path[ch]):

        with open(csv_path[ch], "w") as f:
            f.write("# " + format_config(CURRENT_CONFIG) + "\n")
            f.write("T,mu,P\n")

    check_pressure_metadata(csv_path[ch])


# ============================================================
# LOAD COMPLETED POINTS
# ============================================================

def load_completed(path, has_metadata=False):

    done = set()

    if not os.path.exists(path):
        return done

    try:
        data = np.loadtxt(
            path,
            delimiter=",",
            skiprows=2 if has_metadata else 1,
            ndmin=2
        )

        for row in data:
            done.add(
                (int(row[0]), round(row[1], 8))
            )

    except (ValueError, IndexError):
        pass

    return done


pressure_done = {
    ch: load_completed(csv_path[ch], has_metadata=True)
    for ch in CHANNELS
}

gap_done = load_completed(
    gap_path,
    has_metadata=False
)


# ============================================================
# INITIAL INFORMATION
# ============================================================

print(f"Device: {DEVICE}")
print(f"Pressure type: {PRESSURE}")
print(f"Polyakov: {POLYAKOV}")
print(f"Landau: {LANDAU}")
print(f"aS: {aS}")
print(f"gv: {gv}")
print(f"gd: {gd}")
print(f"Integration: {DIQ_KW}")

for ch in CHANNELS:
    print(f"\n{ch} pressure points loaded: {len(pressure_done[ch])}")
    print(f"{ch} pressure CSV: {csv_path[ch]}")

print(f"\nGap points loaded: {len(gap_done)}")
print(f"Gap CSV: {gap_path}")


# ============================================================
# PARAMETER VERIFICATION
# ============================================================

parameters_verified = False


def print_actual_parameters(point):

    print("\n" + "=" * 65)
    print("ACTUAL PARAMETERS USED BY THE GAP SOLVER")
    print("=" * 65)

    print(f"aS       = {aS}")
    print(f"Lambda   = {point['Lambda']:.12g} MeV")
    print(f"Gs       = {point['Gs']:.12g}")
    print(f"Gv       = {nl.Gv:.12g}")
    print(f"Gd       = {point['Gd']:.12g}")
    print(f"m0       = {point['m0']:.12g} MeV")

    print("-" * 65)

    print(f"Gv/Gs    = {nl.Gv / point['Gs']:.12g}")
    print(f"Gd/Gs    = {point['Gd'] / point['Gs']:.12g}")

    print("=" * 65 + "\n")


# ============================================================
# CALCULATE MISSING POINTS
# ============================================================

start = time.perf_counter()

for T in TRANGE:

    warm = None
    warm_mu = 0.0

    for frac in MU_FRAC:

        mu = frac * T
        key = (int(T), round(mu, 8))

        missing = [ch for ch in CHANNELS if key not in pressure_done[ch]]
        need_pressure = bool(missing)
        need_gap = key not in gap_done

        if not need_pressure and not need_gap:
            continue

        # ----------------------------------------------------
        # GAP EQUATIONS
        # ----------------------------------------------------

        point, warm, gap_status = nl.get_gap_solution(
            T=T,
            mu=mu,
            aS=aS,
            aV=aS,
            aD=aS,
            gv=gv,
            gd=gd,
            polyakov=POLYAKOV,
            cache=gap_cache,
            path=gap_path,
            warm=warm,
        )

        warm_mu = mu

        if not parameters_verified:
            print_actual_parameters(point)
            parameters_verified = True

        # ----------------------------------------------------
        # CONVERGENCE
        # ----------------------------------------------------

        if POLYAKOV:

            residuals = [
                nl.m_constraint_PNJL(warm, T, mu),
                nl.mu_star_constraint_PNJL(warm, T, mu),
                nl.l_constraint_PNJL(warm, T, mu),
                nl.lbar_constraint_PNJL(warm, T, mu)
            ]

        else:

            residuals = [
                nl.m_constraint_NJL(warm[2:], T, mu),
                nl.mu_star_constraint_NJL(warm[2:], T, mu)
            ]

        res = np.linalg.norm(residuals)

        if res >= nl.SOLVER_TOL:
            raise RuntimeError(
                f"Unconverged T={T}, mu={mu}, res={res}"
            )

        # ----------------------------------------------------
        # PRESSURE
        # ----------------------------------------------------

        if need_pressure:

            pressures = compute_pressures(point)

            # only append to channels missing this point (no duplicates
            # when one CSV of a --PionSigma pair is ahead of the other)
            for ch in missing:

                with open(csv_path[ch], "a") as f:
                    f.write(
                        f"{T:d},{mu:.10e},{pressures[ch]:.12e}\n"
                    )

                pressure_done[ch].add(key)

        # ----------------------------------------------------
        # UPDATE GAP CACHE STATUS
        # ----------------------------------------------------

        if need_gap:
            gap_done.add(key)

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        print(
            f"T={T}, mu={mu:.3f} | "
            f"P={'new (' + ','.join(missing) + ')' if need_pressure else 'old'} | "
            f"Gap={gap_status}",
            flush=True
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ============================================================
# LOAD COMPLETE GAP CSV
# ============================================================

gap_data = np.loadtxt(
    gap_path,
    delimiter=",",
    skiprows=1,
    ndmin=2
)

print(f"\nTotal gap points: {len(gap_data)}")


# ============================================================
# PLOT PRESSURE
# ============================================================

def plot_pressure(T_data, MU_data, Z, out_dir, filename, label):

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    if len(Z) >= 3:

        try:
            surf = ax.plot_trisurf(
                T_data,
                MU_data,
                Z,
                cmap="plasma",
                edgecolor="none"
            )

        except Exception:
            surf = ax.scatter(
                T_data,
                MU_data,
                Z,
                c=Z,
                cmap="plasma",
                s=35
            )

    else:
        surf = ax.scatter(
            T_data,
            MU_data,
            Z,
            c=Z,
            cmap="plasma",
            s=35
        )

    fig.colorbar(
        surf,
        ax=ax,
        shrink=0.6,
        pad=0.1,
        label=label
    )

    ax.set_xlabel(r"$T$ [MeV]")
    ax.set_ylabel(r"$\mu$ [MeV]")
    ax.set_zlabel(label)

    ax.set_title(
        f"{label}, Gv/Gs={gv:g}, Gd/Gs={gd:g}"
    )

    ax.view_init(elev=28, azim=-135)

    fig.tight_layout()

    if args.save_plot:
        fig.savefig(
            os.path.join(out_dir, filename),
            dpi=300,
            bbox_inches="tight"
        )
        print(f"Saved: {os.path.join(out_dir, filename)}")


# ============================================================
# LOAD COMPLETE PRESSURE CSVs AND GENERATE PLOTS
# ============================================================

print("\nLoading complete CSV files...")

for ch in CHANNELS:

    data = np.loadtxt(
        csv_path[ch],
        delimiter=",",
        skiprows=2,
        ndmin=2
    )

    if len(data) == 0:
        raise RuntimeError(f"{ch} pressure CSV contains no data!")

    T_data = data[:, 0]
    MU_data = data[:, 1]
    P_data = data[:, 2]

    print(f"Total {ch} pressure points: {len(P_data)}")

    plot_pressure(
        T_data, MU_data, P_data, OUT[ch],
        "pressure_3D.png",
        rf"$P_{{{ch}}}$"
    )

    plot_pressure(
        T_data, MU_data, P_data / T_data**4, OUT[ch],
        "pressure_normalized_3D.png",
        rf"$P_{{{ch}}}/T^4$"
    )


# ============================================================
# FINALIZE
# ============================================================

plt.tight_layout()

print("\nAll data saved" + (" (plots saved too)." if args.save_plot else "."))

for ch in CHANNELS:
    print(f"{ch} pressure CSV: {csv_path[ch]}")
print(f"Gap CSV: {gap_path}")

print(
    f"\nFinished calculations in "
    f"{(time.perf_counter()-start)/60:.2f} min"
)

plt.show()
