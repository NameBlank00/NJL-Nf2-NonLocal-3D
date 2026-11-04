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

import nonlocal_phaseshift as nl
import torch_thermo_diquark as thermo


# ============================================================
# ARGUMENTS
# ============================================================

ap = argparse.ArgumentParser()

ap.add_argument("--no-polyakov", action="store_true")
ap.add_argument("--Sigma", action="store_true")
ap.add_argument("--Pion", action="store_true")
ap.add_argument("--Diquark", action="store_true")
ap.add_argument("--Landau", action="store_true")

args = ap.parse_args()

POLYAKOV = not args.no_polyakov
LANDAU = args.Landau

selected = [
    n for n in ["Sigma", "Pion", "Diquark"]
    if getattr(args, n)
]

if len(selected) > 1:
    ap.error("Choose only one pressure type")

PRESSURE = selected[0] if selected else "Diquark"


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

MU_FRAC = np.linspace(0, 1, 10)
TRANGE = np.rint(np.linspace(100, 300, 10)).astype(int)

DIQ_KW = dict(
    device=DEVICE,
    N_p=584,
    N_k=90,
    dz_deposit=0.5
)

aS, gv, gd = 5.0, 1e-6, 1


# ============================================================
# DIRECTORIES
# ============================================================

OUT = os.path.join(
    HERE,
    "Fluc Pressure",
    "Pnjl" if POLYAKOV else "Njl",
    PRESSURE
)

GAP_OUT = os.path.join(
    HERE,
    "Mean-Field Gap Equations",
    "Pnjl" if POLYAKOV else "Njl"
)

os.makedirs(OUT, exist_ok=True)
os.makedirs(GAP_OUT, exist_ok=True)


# Separate pressure and gap states
pressure_state = f"state{aS:g}_Gv{gv:g}_Gd{gd:g}"
gap_state = f"state{aS:g}_Gv{gv:g}"


# ============================================================
# FILE PATHS
# ============================================================

# Landau changes pressure filenames only
if LANDAU:
    pressure_prefix = "PressureWithLandau"
    pressure_npz_prefix = "pressureWithLandau"
else:
    pressure_prefix = "Pressure"
    pressure_npz_prefix = "pressure"

csv_path = os.path.join(
    OUT,
    f"{pressure_prefix}_{pressure_state}.csv"
)

pressure_npz_path = os.path.join(
    OUT,
    f"{pressure_npz_prefix}_{pressure_state}.npz"
)

# Gap files remain independent of Landau
gap_path = os.path.join(
    GAP_OUT,
    f"GapEquations_{gap_state}.csv"
)

gap_npz_path = os.path.join(
    GAP_OUT,
    f"GapEquations_{gap_state}.npz"
)


# ============================================================
# PRESSURE FUNCTION
# ============================================================

pressure_function = {
    "Sigma": thermo.Sigma_pressure,
    "Pion": thermo.Pion_pressure,
    "Diquark": thermo.diquark_pressure
}[PRESSURE]


# ============================================================
# LOAD EXISTING DATA
# ============================================================

def load_completed(path):

    done = set()

    if os.path.exists(path):

        try:

            data = np.loadtxt(
                path,
                delimiter=",",
                skiprows=1,
                ndmin=2
            )

            for row in data:

                done.add(
                    (int(row[0]), round(row[1], 8))
                )

        except ValueError:
            pass

    return done


pressure_done = load_completed(csv_path)
gap_done = load_completed(gap_path)


# ============================================================
# CREATE CSV FILES IF NECESSARY
# ============================================================

if not os.path.exists(csv_path):

    with open(csv_path, "w") as f:
        f.write("T,mu,P\n")


if not os.path.exists(gap_path):

    with open(gap_path, "w") as f:
        f.write("T,mu,sigma,omega,l,lbar\n")


# ============================================================
# INITIAL INFORMATION
# ============================================================

print(f"Device: {DEVICE}")
print(f"Pressure type: {PRESSURE}")
print(f"Polyakov: {POLYAKOV}")
print(f"Landau: {LANDAU}")
print(f"Gd: {gd}")

print(f"\nPressure points loaded: {len(pressure_done)}")
print(f"Gap points loaded: {len(gap_done)}")

print(f"\nPressure CSV: {csv_path}")
print(f"Gap CSV: {gap_path}")


# ============================================================
# CALCULATE MISSING POINTS
# ============================================================

start = time.perf_counter()

for T in TRANGE:

    warm = None
    warm_mu = 0.0

    for frac in MU_FRAC:

        mu = frac * T

        key = (T, round(mu, 8))

        need_pressure = key not in pressure_done
        need_gap = key not in gap_done

        # Nothing to calculate
        if not need_pressure and not need_gap:
            continue

        # ----------------------------------------------------
        # SOLVE GAP EQUATIONS ONLY IF REQUIRED
        # ----------------------------------------------------

        point, warm = thermo.solve_point_continuation(
            T,
            mu,
            aS=aS,
            aV=aS,
            aD=aS,
            gv=gv,
            gd=gd,
            warm_start=warm,
            warm_mu=warm_mu,
            polyakov=POLYAKOV
        )

        warm_mu = mu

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

            pressure = pressure_function(
                point,
                **DIQ_KW
            ).real

            with open(csv_path, "a") as f:

                f.write(
                    f"{T:d},{mu:.10e},{pressure:.12e}\n"
                )

            pressure_done.add(key)

        # ----------------------------------------------------
        # GAP EQUATIONS
        # ----------------------------------------------------

        if need_gap:

            with open(gap_path, "a") as f:

                f.write(
                    f"{T:d},{mu:.10e},"
                    f"{point['sigma']:.12e},"
                    f"{point['omega']:.12e},"
                    f"{point['l']:.12e},"
                    f"{point['lbar']:.12e}\n"
                )

            gap_done.add(key)

        # ----------------------------------------------------
        # STATUS
        # ----------------------------------------------------

        print(
            f"T={T}, mu={mu:.3f} | "
            f"P={'new' if need_pressure else 'old'} | "
            f"Gap={'new' if need_gap else 'old'}",
            flush=True
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ============================================================
# LOAD COMPLETE PRESSURE CSV
# ============================================================

print("\nLoading complete pressure CSV...")

data = np.loadtxt(
    csv_path,
    delimiter=",",
    skiprows=1,
    ndmin=2
)

if len(data) == 0:

    raise RuntimeError(
        "Pressure CSV contains no data!"
    )

T_data = data[:, 0]
MU_data = data[:, 1]
P_data = data[:, 2]

print(f"Total pressure points: {len(P_data)}")


# ============================================================
# SAVE COMPLETE PRESSURE DATA
# ============================================================

np.savez(
    pressure_npz_path,
    T=T_data,
    mu=MU_data,
    P=P_data
)


# ============================================================
# LOAD AND SAVE COMPLETE GAP DATA
# ============================================================

gap_data = np.loadtxt(
    gap_path,
    delimiter=",",
    skiprows=1,
    ndmin=2
)

np.savez(
    gap_npz_path,
    T=gap_data[:, 0],
    mu=gap_data[:, 1],
    sigma=gap_data[:, 2],
    omega=gap_data[:, 3],
    l=gap_data[:, 4],
    lbar=gap_data[:, 5]
)


# ============================================================
# PLOT PRESSURE
# ============================================================

def plot_pressure(Z, filename, label):

    fig = plt.figure(figsize=(10, 7))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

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

    ax.view_init(
        elev=28,
        azim=-135
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(OUT, filename),
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {filename}")


# ============================================================
# GENERATE PLOTS
# ============================================================

plot_pressure(
    P_data,
    "pressure_3D.png",
    rf"$P_{{{PRESSURE}}}$"
)

plot_pressure(
    P_data / T_data**4,
    "pressure_normalized_3D.png",
    rf"$P_{{{PRESSURE}}}/T^4$"
)


# ============================================================
# FINALIZE
# ============================================================

plt.tight_layout()

print("\nAll data and plots saved.")

print(f"Pressure CSV: {csv_path}")
print(f"Pressure NPZ: {pressure_npz_path}")

print(f"Gap CSV: {gap_path}")
print(f"Gap NPZ: {gap_npz_path}")

print(f"Results: {OUT}")

print(
    f"\nFinished calculations in "
    f"{(time.perf_counter()-start)/60:.2f} min"
)


# ============================================================
# DISPLAY
# ============================================================

plt.show()
