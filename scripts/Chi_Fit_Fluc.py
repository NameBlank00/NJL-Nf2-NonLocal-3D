#!/usr/bin/env python3

import os, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons

# ============================================================
# CONFIGURATION
# ============================================================

HERE = os.path.dirname(os.path.abspath(__file__))

EVEN_ONLY = True
MAX_ORDER = 8

# Strong weighting near mu/T = 0
WEIGHT_SCALE = 0.3  #0-0.3

# ============================================================
# SELECT CSV
# ============================================================

ROOT = os.path.join(HERE, "Fluc Pressure")

files = sorted(glob.glob(
    os.path.join(ROOT, "**", "Pressure_*.csv"),
    recursive=True
))

if not files:
    raise FileNotFoundError(f"No CSV files found in {ROOT}")

print("\nAvailable pressure files:\n")

for i, file in enumerate(files):
    print(f"{i+1}: {os.path.relpath(file, HERE)}")

choice = int(input("\nSelect file (1-n): ")) - 1

if choice not in range(len(files)):
    raise ValueError("Invalid selection")

CSV = files[choice]
print(f"\nSelected: {CSV}")

# ============================================================
# LOAD DATA
# ============================================================

data = np.loadtxt(CSV, delimiter=",", skiprows=1, ndmin=2)

T_data = data[:, 0].astype(int)
MU_data = data[:, 1]
P_data = data[:, 2]

temperatures = np.sort(np.unique(T_data))

# ============================================================
# POLYNOMIAL ORDERS
# ============================================================

orders = (
    list(range(0, MAX_ORDER + 1, 2))
    if EVEN_ONLY else list(range(MAX_ORDER + 1))
)

fit_orders = [n for n in orders if n > 0]

# ============================================================
# WEIGHTED POLYNOMIAL FIT
# ============================================================

chi_results = {}
fit_results = {}

for T in temperatures:

    mask = T_data == T

    x = MU_data[mask] / T
    y = P_data[mask] / T**4

    idx = np.argsort(x)
    x, y = x[idx], y[idx]

    # Require exact mu=0 data
    zero_idx = np.argmin(np.abs(x))

    if not np.isclose(x[zero_idx], 0.0, atol=1e-10):
        print(f"Skipping T={T}: no mu=0 point")
        continue

    y0 = y[zero_idx]

    # Gaussian weighting: strongly prioritise low mu/T
    weights = np.exp(-(x / WEIGHT_SCALE)**2)

    # Fix intercept exactly to numerical mu=0 value
    A = np.column_stack([x**n for n in fit_orders])
    b = y - y0

    Aw = A * np.sqrt(weights[:, None])
    bw = b * np.sqrt(weights)

    coeff, *_ = np.linalg.lstsq(Aw, bw, rcond=None)

    poly = {0: y0}

    for n, c in zip(fit_orders, coeff):
        poly[n] = c

    # chi_n = n! * polynomial coefficient
    chi = {
        n: math.factorial(n) * poly[n]
        for n in orders
    }

    chi_results[T] = chi
    fit_results[T] = (x, y, poly)

if not fit_results:
    raise RuntimeError("No temperatures could be fitted.")

temperatures = np.array(sorted(fit_results))

# ============================================================
# PRINT SUSCEPTIBILITIES
# ============================================================

print("\nSusceptibilities:")

for T in temperatures:

    print(f"\nT = {T} MeV")

    for n in orders:
        print(f"chi_{n} = {chi_results[T][n]:.10e}")

# ============================================================
# CHI_N VS TEMPERATURE
# INDEPENDENT Y-AXES
# ============================================================

fig_chi, axes = plt.subplots(
    len(orders), 1,
    figsize=(11, 3 * len(orders)),
    sharex=True
)

if len(orders) == 1:
    axes = [axes]

plt.subplots_adjust(
    left=0.18,
    right=0.95,
    hspace=0.35
)

lines = {}

for ax, n in zip(axes, orders):

    values = [chi_results[T][n] for T in temperatures]

    line, = ax.plot(
        temperatures,
        values,
        marker="o",
        linewidth=2
    )

    lines[n] = (ax, line)

    ax.set_ylabel(rf"$\chi_{n}$")
    ax.grid(alpha=0.3)

    ax.relim()
    ax.autoscale_view()

axes[-1].set_xlabel(r"$T$ [MeV]")

fig_chi.suptitle(r"Susceptibilities vs Temperature")

# Checkboxes
rax = fig_chi.add_axes([0.025, 0.35, 0.12, 0.3])

labels = [rf"$\chi_{{{n}}}$" for n in orders]

check = CheckButtons(
    rax,
    labels,
    [True] * len(orders)
)

def toggle(label):

    n = orders[labels.index(label)]
    ax, line = lines[n]

    visible = not line.get_visible()

    line.set_visible(visible)
    ax.set_visible(visible)

    fig_chi.canvas.draw_idle()

check.on_clicked(toggle)

# ============================================================
# INTERACTIVE FIT WINDOW
# ============================================================

fig_fit, ax_fit = plt.subplots(figsize=(10, 7))
plt.subplots_adjust(bottom=0.2)

def plot_temperature(index):

    T = temperatures[index]
    x, y, poly = fit_results[T]

    ax_fit.clear()

    ax_fit.scatter(
        x, y,
        color="black",
        s=45,
        label="Numerical data",
        zorder=3
    )

    xx = np.linspace(min(x), max(x), 300)

    yy = sum(
        c * xx**n
        for n, c in poly.items()
    )

    ax_fit.plot(
        xx, yy,
        color="red",
        linewidth=2,
        label="Weighted polynomial fit"
    )

    ax_fit.set_xlabel(r"$\mu/T$")
    ax_fit.set_ylabel(r"$P/T^4$")
    ax_fit.set_title(f"Polynomial fit: T = {T} MeV")

    ax_fit.grid(alpha=0.3)
    ax_fit.legend()

    text = "\n".join(
        rf"$\chi_{n}={chi_results[T][n]:.4e}$"
        for n in orders
    )

    ax_fit.text(
        0.03, 0.97,
        text,
        transform=ax_fit.transAxes,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.85)
    )

    fig_fit.canvas.draw_idle()


plot_temperature(0)

slider_ax = fig_fit.add_axes([0.2, 0.06, 0.65, 0.035])

temperature_slider = Slider(
    slider_ax,
    "Temperature index",
    0,
    len(temperatures) - 1,
    valinit=0,
    valstep=1
)

temperature_slider.on_changed(
    lambda value: plot_temperature(int(value))
)

# ============================================================
# SHOW WINDOWS
# ============================================================

plt.show()
