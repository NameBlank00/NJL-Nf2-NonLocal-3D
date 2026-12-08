"""3D views of cached mean-field thermodynamics over the (T, mu) plane.

Usage (no options besides --help; everything is asked interactively):

    python MF_Thermo_Viewer.py

1. choose the model (1 = PNJL, 2 = NJL);
2. choose one of the CSV files found recursively under MF_Thermodynamics/
   whose path contains a folder named after the model, normally
   MF_Thermodynamics/<model>/Raw/Thermodynamics_state<s>_Gv<gv>_T0<T0>.csv
   as written by MF_EOS.py (columns T, mu [MeV], P [MeV^4], n, s [MeV^3]).
   Files without these columns (e.g. Susceptibilities/Chi2_*.csv) are listed
   too but stop with "Missing columns".

Non-finite rows are dropped and duplicate (T, mu) points averaged. P, n and s
are linearly interpolated (scipy griddata) onto a 120 x 120 (T, mu) grid and
shown as three 3D surfaces with the raw points in red. P is plotted as stored
(-Omega, no vacuum subtraction). Nothing is written to disk.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

import argparse

argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
).parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(HERE, "MF_Thermodynamics")

# =====================================================
# SELECT MODEL
# =====================================================

print("\n========== THERMODYNAMICS 3D PLOTS ==========\n")
print("1. PNJL")
print("2. NJL")

while True:
    choice = input("\nSelect model: ").strip()

    if choice in ("1", "2"):
        model = "PNJL" if choice == "1" else "NJL"
        break

    print("Invalid selection.")

# =====================================================
# FIND ALL CSV FILES RECURSIVELY
# =====================================================

all_files = []

for root, dirs, files in os.walk(BASE_DIR):
    for filename in files:

        if filename.lower().endswith(".csv"):

            path = os.path.join(root, filename)
            relative = os.path.relpath(path, BASE_DIR)
            parts = relative.upper().split(os.sep)

            if model in parts:
                all_files.append(path)

all_files.sort()

if not all_files:
    raise SystemExit(f"No {model} CSV files found.")

# =====================================================
# DISPLAY FILES
# =====================================================

print(f"\n========== AVAILABLE {model} FILES ==========\n")

for i, path in enumerate(all_files, 1):
    print(f"{i}. {os.path.relpath(path, BASE_DIR)}")

print(f"\nTotal files: {len(all_files)}")

# =====================================================
# SELECT FILE
# =====================================================

while True:
    try:
        number = int(input("\nSelect file number: "))
        if 1 <= number <= len(all_files):
            break
    except ValueError:
        pass

    print("Invalid selection.")

csv_path = all_files[number - 1]

# =====================================================
# LOAD DATA
# =====================================================

print(f"\nLoading: {csv_path}")

data = pd.read_csv(csv_path)
data.columns = data.columns.str.strip()

required = ["T", "mu", "P", "n", "s"]

missing = [c for c in required if c not in data.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

data = data[required].apply(pd.to_numeric, errors="coerce")

data = data.replace([np.inf, -np.inf], np.nan).dropna()

data = data.groupby(["T", "mu"], as_index=False).mean()

if len(data) < 3:
    raise ValueError("At least three distinct points are required.")

T = data["T"].to_numpy()
mu = data["mu"].to_numpy()

# =====================================================
# CREATE INTERPOLATION GRID
# =====================================================

T_grid = np.linspace(T.min(), T.max(), 120)
mu_grid = np.linspace(mu.min(), mu.max(), 120)

TT, MM = np.meshgrid(T_grid, mu_grid)

# =====================================================
# PLOT ALL QUANTITIES
# =====================================================

quantities = [
    ("P", r"Pressure $P$ [MeV$^4$]", "Pressure"),
    ("n", r"Number density $n$ [MeV$^3$]", "Number Density"),
    ("s", r"Entropy density $s$ [MeV$^3$]", "Entropy Density")
]

fig = plt.figure(figsize=(20, 7))

for i, (column, zlabel, title) in enumerate(quantities, 1):

    Z = data[column].to_numpy()

    ZZ = griddata(
        (T, mu),
        Z,
        (TT, MM),
        method="linear"
    )

    ax = fig.add_subplot(1, 3, i, projection="3d")

    surface = ax.plot_surface(
        TT,
        MM,
        ZZ,
        cmap="viridis",
        edgecolor="none",
        alpha=0.95
    )

    ax.scatter(
        T, mu, Z,
        color="red",
        s=8,
        label="Original data"
    )

    ax.set_xlabel(r"$T$ [MeV]", labelpad=8)
    ax.set_ylabel(r"$\mu$ [MeV]", labelpad=8)
    ax.set_zlabel(zlabel, labelpad=8)

    ax.set_title(title, fontsize=13)

    ax.view_init(elev=30, azim=-135)

    fig.colorbar(
        surface,
        ax=ax,
        shrink=0.55,
        pad=0.12
    )

    ax.legend(fontsize=8)

# =====================================================
# FINAL DISPLAY
# =====================================================

fig.suptitle(
    f"{model} Thermodynamics\n{os.path.basename(csv_path)}",
    fontsize=16
)

plt.tight_layout()
plt.show()
