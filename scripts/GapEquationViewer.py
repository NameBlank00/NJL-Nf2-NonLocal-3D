#!/usr/bin/env python

import argparse
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

# 3D plots are drawn on a regular (T, mu) grid of --grid x --grid cells,
# linearly interpolated from the data (Delaunay triangulation of the raw
# points); outside the region covered by the data nothing is drawn. Within
# it, a feature narrower than a grid cell (a first-order jump) is drawn one
# cell wide, as the raw triangulation also does. A triangulated surface
# of all raw points (old behaviour) is very slow to draw and rotate for
# tens of thousands of points; use --raw to get it anyway.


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
3D surface plots of cached mean-field gap-equation solutions over the (T, mu)
plane (T and mu in MeV).

Interactive: the script lists the model folders in
  Mean-Field Gap Equations/<model>/        (e.g. NJL, PNJL; "Plots" skipped)
and asks you to pick one, then lists its
  GapEquations_*.csv                       (e.g. GapEquations_state5_Gv1e-06.csv;
                                            any *.csv if none match)
and asks you to pick one. Every column other than T and mu (sigma, omega,
l, lbar for CSVs written by MeanField_Potential.py) gets its own 3D plot.
Non-finite points are dropped; columns with < 3 valid points are skipped.

All figures are shown with plt.show(). Nothing is written to disk unless
--save-plot is given, in which case the PNGs go to
  Mean-Field Gap Equations/<model>/Plots/<csv name>/<column>_3D.png""",
    epilog="""\
examples:
  python GapEquationViewer.py                    # 120x120 grid, show only
  python GapEquationViewer.py --grid 250 --save-plot --dpi 300
  python GapEquationViewer.py --raw              # exact triangulation (slow)""")
parser.add_argument("--grid", type=int, default=120, metavar="N",
                    help="number of grid points per axis (T and mu) onto which "
                         "the scattered data are linearly interpolated for the "
                         "3D surface; larger = sharper first-order jumps but "
                         "slower rendering. Ignored with --raw")
parser.add_argument("--raw", action="store_true",
                    help="skip the regular grid and triangulate all raw "
                         "(T, mu) points with plot_trisurf (old behaviour; "
                         "slow for large files). Falls back to a scatter plot "
                         "if triangulation fails")
parser.add_argument("--dpi", type=int, default=200, metavar="DPI",
                    help="resolution of the saved PNGs (only with --save-plot)")
parser.add_argument("--save-plot", action="store_true",
                    help="also save each 3D plot as a PNG under "
                         "Mean-Field Gap Equations/<model>/Plots/<csv name>/ "
                         "(off by default: plots are only shown)")
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "Mean-Field Gap Equations")

# =====================================================
# SELECT MODEL
# =====================================================

models = sorted([
    name for name in os.listdir(FOLDER)
    if os.path.isdir(os.path.join(FOLDER, name))
    and name != "Plots"
])

if not models:
    raise FileNotFoundError(f"No model folders found in {FOLDER}")

print("\nAvailable models:")

for i, model in enumerate(models, 1):
    print(f"{i}: {model}")

choice = int(input("\nSelect model: "))

if not 1 <= choice <= len(models):
    raise ValueError("Invalid model selection.")

MODEL = models[choice - 1]
MODEL_FOLDER = os.path.join(FOLDER, MODEL)

# =====================================================
# SELECT CSV DATASET
# =====================================================

files = sorted(
    glob.glob(os.path.join(MODEL_FOLDER, "GapEquations_*.csv"))
)

if not files:
    files = sorted(
        glob.glob(os.path.join(MODEL_FOLDER, "*.csv"))
    )

if not files:
    raise FileNotFoundError(f"No CSV files found in {MODEL_FOLDER}")

print(f"\nAvailable datasets in {MODEL}:")

for i, file in enumerate(files, 1):
    print(f"{i}: {os.path.basename(file)}")

choice = int(input("\nSelect dataset: "))

if not 1 <= choice <= len(files):
    raise ValueError("Invalid dataset selection.")

path = files[choice - 1]

# =====================================================
# LOAD CSV
# =====================================================

data = np.genfromtxt(
    path,
    delimiter=",",
    names=True,
    dtype=float,
    encoding=None
)

if data.size == 0:
    raise RuntimeError("Selected CSV contains no data.")

data = np.atleast_1d(data)

columns = list(data.dtype.names)

if "T" not in columns or "mu" not in columns:
    raise ValueError("CSV must contain T and mu columns.")

T = data["T"]
mu = data["mu"]

# Automatically detect all gap-equation variables
variables = [
    name for name in columns
    if name not in ("T", "mu")
]

if not variables:
    raise ValueError("No gap-equation variables found.")

print(f"\nLoaded: {os.path.basename(path)}")
print(f"Total points: {len(T)}")
print(f"T range: {np.nanmin(T)} - {np.nanmax(T)}")
print(f"mu range: {np.nanmin(mu)} - {np.nanmax(mu)}")

print("\nDetected gap equations:")

for name in variables:
    print(f"- {name}")

# =====================================================
# OUTPUT DIRECTORY
# =====================================================

OUT = os.path.join(
    MODEL_FOLDER,
    "Plots",
    os.path.splitext(os.path.basename(path))[0]
)

if args.save_plot:
    os.makedirs(OUT, exist_ok=True)

# =====================================================
# REGULAR GRID FOR THE 3D SURFACES
# =====================================================

def grid_surface(x, y, z, n):
    """Interpolate scattered (x, y, z) onto an n x n grid (linear, on the
    Delaunay triangulation). Grid nodes outside the convex hull of the data
    are NaN (not drawn)."""
    from scipy.interpolate import LinearNDInterpolator

    # duplicate (T, mu) points: keep the first
    _, idx = np.unique(np.column_stack([np.round(x, 8), np.round(y, 8)]),
                       axis=0, return_index=True)
    x, y, z = x[idx], y[idx], z[idx]

    xs = np.linspace(x.min(), x.max(), n)
    ys = np.linspace(y.min(), y.max(), n)
    X, Y = np.meshgrid(xs, ys)

    # scale both axes to [0, 1] so the triangulation is not stretched
    sx = (x.max() - x.min()) or 1.0
    sy = (y.max() - y.min()) or 1.0
    pts = np.column_stack([(x - x.min()) / sx, (y - y.min()) / sy])
    q = np.column_stack([((X - x.min()) / sx).ravel(), ((Y - y.min()) / sy).ravel()])

    Z = LinearNDInterpolator(pts, z)(q)   # NaN outside the data's hull
    return X, Y, Z.reshape(X.shape)


# =====================================================
# GENERATE 3D PLOTS
# =====================================================

for name in variables:

    Z = data[name]

    valid = (
        np.isfinite(T)
        & np.isfinite(mu)
        & np.isfinite(Z)
    )

    if valid.sum() < 3:
        print(f"Skipping {name}: insufficient valid points.")
        continue

    fig = plt.figure(figsize=(11, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    surf = None
    if not args.raw:
        try:
            TT, MM, ZZ = grid_surface(T[valid], mu[valid], Z[valid], args.grid)
            surf = ax.plot_surface(
                TT, MM, ZZ,
                cmap="plasma",
                vmin=np.nanmin(ZZ), vmax=np.nanmax(ZZ),
                rstride=1, cstride=1,
                linewidth=0,
                antialiased=False
            )
        except Exception as e:
            print(f"Grid interpolation failed for {name}: {e}; using raw points.")
            surf = None

    if surf is None:
        try:

            surf = ax.plot_trisurf(
                T[valid],
                mu[valid],
                Z[valid],
                cmap="plasma",
                linewidth=0.1,
                antialiased=True
            )

        except Exception as e:

            print(f"Triangulation failed for {name}: {e}")
            print("Using scatter plot instead.")

            surf = ax.scatter(
                T[valid],
                mu[valid],
                Z[valid],
                c=Z[valid],
                cmap="plasma",
                s=35
            )

    fig.colorbar(
        surf,
        ax=ax,
        shrink=0.65,
        pad=0.1,
        label=name
    )

    ax.set_xlabel(r"$T$ [MeV]")
    ax.set_ylabel(r"$\mu$ [MeV]")
    ax.set_zlabel(name)

    ax.set_title(
        f"{MODEL} {name} Gap Equation"
    )

    ax.view_init(
        elev=28,
        azim=-135
    )

    fig.tight_layout()

    filename = f"{name}_3D.png"

    if args.save_plot:
        fig.savefig(
            os.path.join(OUT, filename),
            dpi=args.dpi,
            bbox_inches="tight"
        )

        print(f"Saved: {filename}")

# =====================================================
# FINAL
# =====================================================

print("\n" + "=" * 50)
print("PLOTTING COMPLETED")
print(f"Model       : {MODEL}")
print(f"Dataset     : {os.path.basename(path)}")
print(f"Variables   : {len(variables)}")
print(f"Total points: {len(T)}")
print(f"Output      : {OUT if args.save_plot else '(not saved; use --save-plot)'}")
print("=" * 50)

plt.show()
