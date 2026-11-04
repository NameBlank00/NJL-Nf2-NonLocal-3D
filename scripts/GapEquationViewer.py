#!/usr/bin/env python

import os, glob
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "Model Gap Equations")

files = sorted(glob.glob(os.path.join(FOLDER, "GapEquations_*.csv")))

if not files:
    raise FileNotFoundError(f"No CSV files in {FOLDER}")

print("\nAvailable datasets:")
for i, f in enumerate(files, 1):
    print(f"{i}: {os.path.basename(f)}")

choice = int(input("\nSelect dataset: "))
path = files[choice - 1]

data = np.genfromtxt(path, delimiter=",", names=True)

T = data["T"]
mu = data["mu"]

names = ["sigma", "omega", "l", "lbar"]
ncols = len(data.dtype.names)

if ncols < 6:
    names = names[:2]

OUT = os.path.join(
    FOLDER, "Plots", os.path.splitext(os.path.basename(path))[0]
)
os.makedirs(OUT, exist_ok=True)

print(f"\nLoaded {len(T)} points.")
print(f"T range: {T.min()} - {T.max()}")
print(f"mu range: {mu.min()} - {mu.max()}")

for name in names:

    Z = data[name]

    valid = np.isfinite(T) & np.isfinite(mu) & np.isfinite(Z)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_trisurf(
        T[valid], mu[valid], Z[valid],
        cmap="plasma",
        linewidth=0.1,
        antialiased=True
    )

    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1, label=name)

    ax.set_xlabel(r"$T$ [MeV]")
    ax.set_ylabel(r"$\mu$ [MeV]")
    ax.set_zlabel(name)
    ax.set_title(f"{name} gap equation")

    ax.view_init(elev=28, azim=-135)
    fig.tight_layout()


print(f"\nPlots saved to: {OUT}")

plt.show()
