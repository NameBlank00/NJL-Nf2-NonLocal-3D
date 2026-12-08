"""Diquark and pion pole masses vs temperature (non-local NJL/PNJL, torch).

For T = Tmin, Tmin+dT, ..., Tmax: solve the gap equations
(torch_thermo_diquark.solve_point -> MeanField_Potential), build ImPi on the
deposit grid with TorchDeltaCalculator (diquark, fugacity pair "12") and
TorchPionCalculator, take Re Pi by FFT Kramers-Kronig, and locate the first
zero of 1 - 2 G Re Pi(z, P) in [plot_zmin, plot_zmax].  Writes
poles_T<Tmin>-<Tmax>_mu<mu>.npz in the current directory and shows the plot
(PoleMass_T<Tmin>-<Tmax>_mu<mu>.png only with --save-plot, or --save FILE).
"""

from scipy.integrate import simpson

import argparse
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys
import time

import numpy as np
import torch

torch.cuda.empty_cache()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import nonlocal_phaseshift as nl  # gap solver + roots (SU2Diquark not needed)
from TorchDeltaCalculator import TorchDeltaCalculator, TorchDeltaExactCalculator, TorchPionCalculator, gauss_legendre_panels, form_factor

from torch_thermo_diquark import solve_point_continuation, solve_point

import numpy as np
import torch


torch.cuda.empty_cache()
import matplotlib.pyplot as plt



def find_pion_pole(
    calc,
    P,
    z_min,
    z_max,
    dz=1.0,
):
    """
    Find the first zero of

        1 - 2 Gs Re Pi(z,P) = 0

    """

    z = torch.arange(
        z_min,
        z_max + dz,
        dz,
        device=calc.device,
        dtype=calc.dtype,
    )

    # ------------------------------------------------------------
    # Calculate Im Pi
    # ------------------------------------------------------------

    im = calc.im_pi(
        z,
        [P],
    )

    # ------------------------------------------------------------
    # KK transform
    # ------------------------------------------------------------

    re = calc.re_pi_kk(
        z,
        im,
    )[0]

    # ------------------------------------------------------------
    # Pole denominator
    # ------------------------------------------------------------

    D = (
        1.0
        - 3.5 * calc.Gs * re
    )

    valid = (
        torch.isfinite(D[:-1])
        &
        torch.isfinite(D[1:])
    )

    crossing = (
        valid
        &
        (
            D[:-1] * D[1:] <= 0.0
        )
    )

    indices = torch.nonzero(
        crossing,
        as_tuple=False,
    ).flatten()

    if len(indices) == 0:
        return None

    i = int(indices[0].item())

    z1 = z[i]
    z2 = z[i + 1]

    D1 = D[i]
    D2 = D[i + 1]

    # Linear interpolation
    z_pole = (
        z1
        - D1 * (z2 - z1)
        / (D2 - D1)
    )

    return float(
        z_pole.detach().cpu()
    )



# def main():
#     # ============================================================
#     # ARGUMENTS
#     # ============================================================
#     p = argparse.ArgumentParser()

#     p.add_argument(
#         "--T",
#         nargs="+",
#         type=float,
#         default=[10.0],
#         help="Temperature: --T 200 or --T 0 200",
#     )

#     p.add_argument(
#         "--mu",
#         nargs="+",
#         type=float,
#         default=[0.0],
#         help="Chemical potential: --mu 0 or --mu 0 50",
#     )

#     p.add_argument(
#         "--dT",
#         type=float,
#         default=20.0,
#         help="Temperature step size",
#     )

#     p.add_argument(
#         "--dmu",
#         type=float,
#         default=20.0,
#         help="Chemical-potential step size",
#     )

#     p.add_argument(
#         "--plot",
#         choices=["none", "mass", "repi", "debug", "all"],
#         default="mass",
#         help="Plot type",
#     )

#     args = p.parse_args()

#     # ============================================================
#     # VALIDATE ARGUMENTS
#     # ============================================================
#     if len(args.T) not in (1, 2):
#         p.error("--T must contain either one value or two values")

#     if len(args.mu) not in (1, 2):
#         p.error("--mu must contain either one value or two values")

#     if len(args.T) == 2 and len(args.mu) == 2:
#         p.error(
#             "Specify either a temperature range OR a chemical-potential "
#             "range, not both."
#         )

#     if args.dT <= 0.0:
#         p.error("--dT must be positive")

#     if args.dmu <= 0.0:
#         p.error("--dmu must be positive")

#     # ============================================================
#     # MODEL
#     # ============================================================
#     state = "5"
#     gv = 1e-4
#     gd = 1.0
#     T0 = 270.0
#     polyakov = False

#     # Pion momentum
#     P = 0.0

#     # Form factors
#     a_S = 5
#     a_V = 5
#     a_D = 5

#     # Device
#     device = "cuda"

#     # Numerical parameters
#     N_p = 384
#     N_k = 64
#     p_max = 10000.0
#     dz = 1.0
#     z_deposit_max = 13000.0

#     # ============================================================
#     # BUILD SCAN
#     # ============================================================
#     scan_points = []

#     # ------------------------------------------------------------
#     # Temperature scan
#     # ------------------------------------------------------------
#     if len(args.T) == 2:
#         T_start = args.T[0]
#         T_end = args.T[1]

#         direction = 1.0 if T_end >= T_start else -1.0

#         T_values = np.arange(
#             T_start,
#             T_end + direction * 0.5 * args.dT,
#             direction * args.dT,
#         )

#         # Explicitly include endpoint
#         if not np.isclose(T_values[-1], T_end):
#             T_values = np.append(T_values, T_end)

#         mu_fixed = args.mu[0]

#         for T in T_values:
#             scan_points.append(
#                 (float(T), float(mu_fixed))
#             )

#     # ------------------------------------------------------------
#     # Chemical-potential scan
#     # ------------------------------------------------------------
#     elif len(args.mu) == 2:
#         mu_start = args.mu[0]
#         mu_end = args.mu[1]

#         direction = 1.0 if mu_end >= mu_start else -1.0

#         mu_values = np.arange(
#             mu_start,
#             mu_end + direction * 0.5 * args.dmu,
#             direction * args.dmu,
#         )

#         # Explicitly include endpoint
#         if not np.isclose(mu_values[-1], mu_end):
#             mu_values = np.append(mu_values, mu_end)

#         T_fixed = args.T[0]

#         for mu in mu_values:
#             scan_points.append(
#                 (float(T_fixed), float(mu))
#             )

#     # ------------------------------------------------------------
#     # Single point
#     # ------------------------------------------------------------
#     else:
#         scan_points.append(
#             (
#                 float(args.T[0]),
#                 float(args.mu[0]),
#             )
#         )

#     # ============================================================
#     # RESULTS
#     # ============================================================
#     results = []
#     repi_results = {}
#     debug_results = {}

#     # ============================================================
#     # DEBUG TEMPERATURES
#     #
#     # Three temperatures spanning the requested T range.
#     # Only used for --plot debug/all.
#     # ============================================================
#     if len(args.T) == 2:
#         debug_temperatures = np.linspace(
#             args.T[0],
#             args.T[1],
#             3,
#         )
#     else:
#         debug_temperatures = None

#     # ============================================================
#     # RePi TEMPERATURES
#     #
#     # Four temperatures spanning the requested T range.
#     # ============================================================
#     if len(args.T) == 2:
#         repi_temperatures = np.linspace(
#             args.T[0],
#             args.T[1],
#             4,
#         )
#     else:
#         repi_temperatures = None

#     # ============================================================
#     # TEMPERATURE / MU LOOP
#     # ============================================================
#     for T, mu in scan_points:

#         print()
#         print("=" * 80)
#         print(
#             f"T = {T:.3f} MeV    "
#             f"mu = {mu:.3f} MeV"
#         )
#         print("=" * 80)

#         # --------------------------------------------------------
#         # Solve gap equations
#         # --------------------------------------------------------
#         point, _ = solve_point_continuation(
#             T=T,
#             mu=mu,
#             state=state,
#             gv=gv,
#             gd=gd,
#             T0=T0,
#             warm_start=None,
#             warm_mu=0.0,
#             polyakov=polyakov,
#         )

#         # --------------------------------------------------------
#         # Parameters
#         # --------------------------------------------------------
#         sigma = point["sigma"]
#         omega = point["omega"]
#         Lambda = point["Lambda"]
#         Gs = point["Gs"]
#         m0 = point["m0"]
#         Gd = point["Gd"]
#         l = point["l"]
#         lbar = point["lbar"]

#         print(f"sigma  = {sigma:.8f}")
#         print(f"omega  = {omega:.8f}")
#         print(f"Lambda = {Lambda:.8f}")
#         print(f"Gs     = {Gs:.8e}")
#         print(f"Gd     = {Gd:.8e}")
#         print(f"l      = {l:.8f}")
#         print(f"lbar   = {lbar:.8f}")

#         # --------------------------------------------------------
#         # Build pion calculator
#         # --------------------------------------------------------
#         calc = TorchPionCalculator(
#             sigma=sigma,
#             omega=omega,
#             l=l,
#             lbar=lbar,
#             Lambda=Lambda,
#             Gs=Gs,
#             m0=m0,
#             T=T,
#             mu=mu,
#             a_S=a_S,
#             a_V=a_V,
#             a_D=a_D,
#             Gd=Gd,
#             include_diag=False,
#             include_mixed=True,
#             device=device,
#             N_p=N_p,
#             N_k=N_k,
#             p_max=p_max,
#             dz_deposit=dz,
#             z_deposit_max=z_deposit_max,
#         )

#         # ========================================================
#         # M(p=0)
#         # ========================================================
#         p0 = torch.tensor(
#             0.0,
#             device=device,
#             dtype=calc.dtype,
#         )

#         f0 = form_factor(
#             a_S,
#             p0,
#             Lambda,
#         )

#         if torch.is_tensor(f0):
#             f0 = float(
#                 f0.detach().cpu()
#             )

#         M0 = float(
#             m0 + sigma * f0
#         )

#         threshold = 2.0 * M0

#         print(
#             f"M(0)   = {M0:.6f} MeV"
#         )

#         print(
#             f"2M(0)  = {threshold:.6f} MeV"
#         )

#         # ========================================================
#         # FIND PION POLE
#         # ========================================================
#         z_pole = find_pion_pole(
#             calc=calc,
#             P=P,
#             z_min=1.0,
#             z_max=min(
#                 12000.0,
#                 z_deposit_max,
#             ),
#             dz=dz,
#         )

#         if z_pole is None:
#             print("Pion pole: NOT FOUND")
#         else:
#             print(
#                 f"Pion pole = "
#                 f"{z_pole:.6f} MeV"
#             )

#         # ========================================================
#         # RePi DATA
#         #
#         # Only calculate if this T is one of the four selected
#         # temperatures.
#         # ========================================================
#         if (
#             args.plot in ("repi", "all")
#             and repi_temperatures is not None
#             and any(
#                 np.isclose(T, Tp)
#                 for Tp in repi_temperatures
#             )
#         ):

#             print(
#                 f"Calculating RePi at T={T:.3f} MeV..."
#             )

#             z_plot_max = 3000.0

#             z_plot = torch.arange(
#                 0.0,
#                 z_plot_max + dz,
#                 dz,
#                 device=device,
#                 dtype=calc.dtype,
#             )

#             P_tensor = torch.tensor(
#                 [P],
#                 device=device,
#                 dtype=calc.dtype,
#             )

#             # ImPi
#             im_plot = calc.im_pi(
#                 z_plot,
#                 P_tensor,
#             )

#             # RePi through KK
#             re_plot = calc.re_pi_kk(
#                 z_plot,
#                 im_plot,
#             )[0]

#             repi_results[float(T)] = (
#                 z_plot.detach().cpu().numpy(),
#                 re_plot.detach().cpu().numpy(),
#             )

#             del im_plot
#             del re_plot
#             del z_plot
#             del P_tensor

#         # ========================================================
#         # DEBUG DATA
#         #
#         # D(z) = 1 - 2 Gs RePi(z,P)
#         # ========================================================
#         if (
#             args.plot in ("debug", "all")
#             and debug_temperatures is not None
#             and any(
#                 np.isclose(T, Td)
#                 for Td in debug_temperatures
#             )
#         ):

#             print(
#                 f"Calculating debug function at T={T:.3f} MeV..."
#             )

#             z_debug_max = 3000.0

#             z_debug = torch.arange(
#                 0.0,
#                 z_debug_max + dz,
#                 dz,
#                 device=device,
#                 dtype=calc.dtype,
#             )

#             P_tensor = torch.tensor(
#                 [P],
#                 device=device,
#                 dtype=calc.dtype,
#             )

#             # ImPi
#             im_debug = calc.im_pi(
#                 z_debug,
#                 P_tensor,
#             )

#             # RePi
#             re_debug = calc.re_pi_kk(
#                 z_debug,
#                 im_debug,
#             )[0]

#             # Pole denominator
#             D_debug = (
#                 1.0
#                 - 2
#                 * Gs
#                 * re_debug
#             )

#             debug_results[float(T)] = (
#                 z_debug.detach().cpu().numpy(),
#                 D_debug.detach().cpu().numpy(),
#             )

#             del im_debug
#             del re_debug
#             del D_debug
#             del z_debug
#             del P_tensor

#         # ========================================================
#         # SAVE RESULTS
#         # ========================================================
#         results.append(
#             {
#                 "T": float(T),
#                 "mu": float(mu),
#                 "sigma": float(sigma),
#                 "omega": float(omega),
#                 "M0": float(M0),
#                 "threshold": float(threshold),
#                 "z_pole": z_pole,
#             }
#         )

#         # ========================================================
#         # CLEAR CUDA MEMORY
#         # ========================================================
#         del calc

#         if device == "cuda":
#             torch.cuda.empty_cache()

#     # ============================================================
#     # SUMMARY
#     # ============================================================
#     print()
#     print("=" * 90)
#     print("SUMMARY")
#     print("=" * 90)

#     print(
#         f"{'T':>10}"
#         f"{'mu':>10}"
#         f"{'M(0)':>15}"
#         f"{'2M(0)':>15}"
#         f"{'z_pole':>15}"
#     )

#     print("-" * 90)

#     for r in results:

#         if r["z_pole"] is None:
#             pole = "None"
#         else:
#             pole = f"{r['z_pole']:.6f}"

#         print(
#             f"{r['T']:10.3f}"
#             f"{r['mu']:10.3f}"
#             f"{r['M0']:15.6f}"
#             f"{r['threshold']:15.6f}"
#             f"{pole:>15}"
#         )

#     # ============================================================
#     # MASS / POLE PLOT
#     # ============================================================
#     if args.plot in ("mass", "all"):

#         if len(args.T) == 2:
#             x_plot = np.array([
#                 r["T"] for r in results
#             ])
#             xlabel = r"$T$ [MeV]"
#             title = rf"$\mu={args.mu[0]:.1f}$ MeV"
#         else:
#             x_plot = np.array([
#                 r["mu"] for r in results
#             ])
#             xlabel = r"$\mu$ [MeV]"
#             title = rf"$T={args.T[0]:.1f}$ MeV"

#         M0_plot = np.array([
#             r["M0"] for r in results
#         ])

#         threshold_plot = np.array([
#             r["threshold"] for r in results
#         ])

#         pole_x = np.array([
#             r["T"] if len(args.T) == 2 else r["mu"]
#             for r in results
#             if r["z_pole"] is not None
#         ])

#         pole_z = np.array([
#             r["z_pole"]
#             for r in results
#             if r["z_pole"] is not None
#         ])

#         fig, ax = plt.subplots(
#             figsize=(9, 6)
#         )

#         ax.plot(
#             x_plot,
#             M0_plot,
#             "o-",
#             color="tab:blue",
#             linewidth=2,
#             markersize=5,
#             label=r"$M(p=0)$",
#         )

#         ax.plot(
#             x_plot,
#             threshold_plot,
#             "--",
#             color="tab:orange",
#             linewidth=2,
#             label=r"$2M(p=0)$",
#         )

#         if len(pole_x) > 0:
#             ax.plot(
#                 pole_x,
#                 pole_z,
#                 "s-",
#                 color="tab:red",
#                 linewidth=2,
#                 markersize=5,
#                 label=r"$m_\pi$ / pole",
#             )

#         ax.set_xlabel(
#             xlabel,
#             fontsize=14,
#         )

#         ax.set_ylabel(
#             r"Mass / energy [MeV]",
#             fontsize=14,
#         )

#         ax.set_title(
#             title,
#             fontsize=14,
#         )

#         ax.grid(
#             True,
#             alpha=0.3,
#         )

#         ax.legend(
#             fontsize=11,
#         )

#         fig.tight_layout()
#         plt.show()

#     # ============================================================
#     # RePi PLOT
#     # ============================================================
#     if (
#         args.plot in ("repi", "all")
#         and len(repi_results) > 0
#     ):

#         fig, ax = plt.subplots(
#             figsize=(9, 6)
#         )

#         colors = [
#             "tab:blue",
#             "tab:orange",
#             "tab:green",
#             "tab:red",
#         ]

#         for color, T in zip(
#             colors,
#             sorted(repi_results.keys()),
#         ):

#             z, re = repi_results[T]

#             ax.plot(
#                 z,
#                 re,
#                 linewidth=2,
#                 color=color,
#                 label=rf"$T={T:.0f}$ MeV",
#             )

#         ax.axhline(
#             0.0,
#             color="black",
#             linewidth=0.8,
#             alpha=0.5,
#         )

#         ax.set_xlabel(
#             r"$z$ [MeV]",
#             fontsize=14,
#         )

#         ax.set_ylabel(
#             r"$\mathrm{Re}\,\Pi(z,P)$",
#             fontsize=14,
#         )

#         ax.set_title(
#             rf"$P={P:.1f}$ MeV, "
#             rf"$\mu={args.mu[0]:.1f}$ MeV",
#             fontsize=14,
#         )

#         ax.grid(
#             True,
#             alpha=0.3,
#         )

#         ax.legend(
#             fontsize=11,
#         )

#         fig.tight_layout()
#         plt.show()

#     # ============================================================
#     # DEBUG PLOT
#     #
#     # D(z) = 1 - 2 Gs RePi(z,P)
#     #
#     # The pole is where D(z) crosses zero.
#     # ============================================================
#     if (
#         args.plot in ("debug", "all")
#         and len(debug_results) > 0
#     ):

#         fig, ax = plt.subplots(
#             figsize=(9, 6)
#         )

#         colors = [
#             "tab:blue",
#             "tab:orange",
#             "tab:red",
#         ]

#         for color, T in zip(
#             colors,
#             sorted(debug_results.keys()),
#         ):

#             z, D = debug_results[T]

#             ax.plot(
#                 z,
#                 D,
#                 linewidth=2,
#                 color=color,
#                 label=rf"$T={T:.0f}$ MeV",
#             )

#         # Zero line
#         ax.axhline(
#             0.0,
#             color="black",
#             linestyle="--",
#             linewidth=1.2,
#         )

#         ax.set_xlabel(
#             r"$z$ [MeV]",
#             fontsize=14,
#         )

#         ax.set_ylabel(
#             r"$1-2G_s\,\mathrm{Re}\,\Pi(z,P)$",
#             fontsize=14,
#         )

#         if len(args.T) == 2:
#             title_mu = args.mu[0]
#         else:
#             title_mu = args.mu[0]

#         ax.set_title(
#             rf"Pole debug: "
#             rf"$P={P:.1f}$ MeV, "
#             rf"$\mu={title_mu:.1f}$ MeV",
#             fontsize=14,
#         )

#         ax.grid(
#             True,
#             alpha=0.3,
#         )

#         ax.legend(
#             fontsize=11,
#         )

#         fig.tight_layout()
#         plt.show()

#     return results, repi_results, debug_results


# if __name__ == "__main__":
#     results, repi_results, debug_results = main()




def plot_impi_pion_diquark(T, mu, P, point, device="cuda",
                           N_p=384, N_k=64, p_max=10000.0,
                           dz=1.0, z_deposit_max=13000.0):
    sigma = point["sigma"]
    omega = point["omega"]
    Lambda = point["Lambda"]
    Gs = point["Gs"]
    m0 = point["m0"]
    Gd = point["Gd"]
    l = point["l"]
    lbar = point["lbar"]
    fugacities = point["fugacities"]

    a_S = point["a_S"]
    a_V = point["a_V"]
    a_D = point["a_D"]

    # ------------------------------------------------------------
    # PION CALCULATOR
    # ------------------------------------------------------------

    pion = TorchPionCalculator(
        sigma=sigma,
        omega=omega,
        l=l,
        lbar=lbar,
        Lambda=Lambda,
        Gs=Gs,
        m0=m0,
        T=T,
        mu=mu,
        a_S=a_S,
        a_V=a_V,
        a_D=a_D,
        Gd=Gd,
        include_diag=False,
        include_mixed=True,
        device=device,
        N_p=N_p,
        N_k=N_k,
        p_max=p_max,
        dz_deposit=dz,
        z_deposit_max=z_deposit_max,
    )

    # ------------------------------------------------------------
    # DIQUARK CALCULATOR
    # ------------------------------------------------------------

    diquark = TorchDeltaCalculator(
        sigma=sigma,
        omega=omega,
        fugacities=fugacities,
        Lambda=Lambda,
        Gs=Gs,
        m0=m0,
        T=T,
        mu=mu,
        a_S=a_S,
        a_V=a_V,
        a_D=a_D,
        Gd=Gd,
        include_diag=False,
        include_mixed=True,
        device=device,
        N_p=N_p,
        N_k=N_k,
        p_max=p_max,
        dz_deposit=dz,
        z_deposit_max=z_deposit_max,
    )

    # ------------------------------------------------------------
    # COMMON z GRID
    # ------------------------------------------------------------

    z_max = min(3000.0, z_deposit_max)

    z = torch.arange(
        0.0,
        z_max + dz,
        dz,
        device=device,
        dtype=pion.dtype,
    )

    P_tensor = torch.tensor(
        [P],
        device=device,
        dtype=pion.dtype,
    )

    # ------------------------------------------------------------
    # Im Pi -- PION
    # ------------------------------------------------------------

    print("Calculating pion ImPi...")

    im_pion = pion.im_pi(
        z,
        P_tensor,
    )[0]

    # ------------------------------------------------------------
    # Im Pi -- DIQUARK
    # ------------------------------------------------------------

    print("Calculating diquark ImPi...")

    im_diquark = diquark.im_pi(
        z,
        P_tensor,
    )[0]

    # ------------------------------------------------------------
    # MOVE TO CPU
    # ------------------------------------------------------------

    z_np = z.detach().cpu().numpy()
    im_pion_np = im_pion.detach().cpu().numpy()
    im_diquark_np = im_diquark.detach().cpu().numpy()

    # ------------------------------------------------------------
    # PLOT
    # ------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        z_np,
        im_pion_np,
        color="tab:blue",
        linewidth=2,
        label=r"$\mathrm{Im}\,\Pi_{\pi}$",
    )

    ax.plot(
        z_np,
        im_diquark_np,
        color="tab:red",
        linewidth=2,
        label=r"$\mathrm{Im}\,\Pi_{D}$",
    )

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.8,
        alpha=0.5,
    )

    ax.set_xlabel(
        r"$z$ [MeV]",
        fontsize=14,
    )

    ax.set_ylabel(
        r"$\mathrm{Im}\,\Pi(z,P)$",
        fontsize=14,
    )

    ax.set_title(
        rf"$T={T:.1f}$ MeV, $\mu={mu:.1f}$ MeV, $P={P:.1f}$ MeV",
        fontsize=14,
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend(
        fontsize=11,
    )

    fig.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # CLEAN UP GPU
    # ------------------------------------------------------------

    del pion
    del diquark
    del z
    del P_tensor
    del im_pion
    del im_diquark

    if device == "cuda":
        torch.cuda.empty_cache()

    return z_np, im_pion_np, im_diquark_np# ================================================================



def main():
    import argparse
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    PAIR = "12"

    ap = argparse.ArgumentParser(
        description=(
            "Diquark and pion pole masses vs temperature in the non-local NJL/PNJL\n"
            "model (GPU/torch).\n\n"
            "For each T in arange(Tmin, Tmax + dT/2, dT) at fixed quark mu and total\n"
            "momentum P:\n"
            "  1. gap equations via torch_thermo_diquark.solve_point (cold start each T)\n"
            "  2. diquark ImPi (TorchDeltaCalculator, fugacity pair '12') and pion ImPi\n"
            "     (TorchPionCalculator, mixed terms only) on the deposit z-grid\n"
            "  3. Re Pi by FFT Kramers-Kronig; pole = first sign change of\n"
            "     1 - 2 Gd Re Pi_D (diquark) and 1 - 2 Gs Re Pi_pi (pion) inside\n"
            "     [--plot_zmin, --plot_zmax], linearly interpolated (NaN if none).\n"
            "Also records the threshold 2(m0 + sigma).\n\n"
            "IMPORTANT: the parameter set / form factors are HARDCODED to state 5\n"
            "(aS=aV=aD=5 in solve_point and the pion calculator); --state is parsed\n"
            "but not used.\n\n"
            "Writes to the current directory:\n"
            "  poles_T<Tmin>-<Tmax>_mu<mu>.npz   T, diquark_pole, pion_pole, sigma, m0, threshold\n"
            "  PoleMass_T<Tmin>-<Tmax>_mu<mu>.png (only with --save-plot / --save FILE)\n"
            "and opens the plot window. Units: T, mu, P, z in MeV."
        ),
        epilog=(
            "examples:\n"
            "  python Mass.py 10 300\n"
            "  python Mass.py 150 250 --dT 5 --mu 50 --gd 0.75\n"
            "  python Mass.py 100 200 --no-polyakov --P 200 --plot_zmax 2000 --save poles_NJL.png\n"
        ),
        formatter_class=type("HelpFmt", (argparse.ArgumentDefaultsHelpFormatter,
                                         argparse.RawDescriptionHelpFormatter), {}),
    )
    g = ap.add_argument_group("scan")
    g.add_argument("Tmin", type=float, help="First temperature in MeV.")
    g.add_argument("Tmax", type=float, help="Last temperature in MeV (>= Tmin; included).")
    g.add_argument("--dT", type=float, default=2.0, help="Temperature step in MeV (> 0).")
    g.add_argument("--mu", type=float, default=0.0, help="Quark chemical potential in MeV.")
    g.add_argument("--P", type=float, default=0.0,
                   help="Total 3-momentum of the diquark/pion in MeV (P=0: rest-frame "
                        "pole mass).")

    g = ap.add_argument_group("model")
    g.add_argument("--state", default="5",
                   help="UNUSED: the code always uses state 5 (see description).")
    g.add_argument("--gv", type=float, default=1e-4, help="Vector coupling ratio Gv/Gs.")
    g.add_argument("--gd", type=float, default=1.0,
                   help="Diquark coupling ratio Gd/Gs (diquark polarization and pole "
                        "condition).")
    g.add_argument("--T0", type=float, default=270.0,
                   help="Polyakov-loop potential parameter T0 in MeV (PNJL only).")
    g.add_argument("--polyakov", action=argparse.BooleanOptionalAction, default=True,
                   help="PNJL (--polyakov) or NJL with l=lbar=1 (--no-polyakov).")

    g = ap.add_argument_group("numerics")
    g.add_argument("--N_p", type=int, default=384,
                   help="Gauss-Legendre nodes in loop momentum |p| for the ImPi "
                        "calculators.")
    g.add_argument("--N_k", type=int, default=64,
                   help="Gauss-Legendre nodes in cos(theta) for the ImPi calculators.")
    g.add_argument("--dz", type=float, default=1.0,
                   help="Energy bin width of the ImPi deposit grid / KK transform, in MeV.")
    g.add_argument("--z_deposit_max", type=float, default=13000.0,
                   help="Maximum |z| of the deposit grid in MeV (KK support).")
    g.add_argument("--plot_zmin", type=float, default=0.0,
                   help="Lower end of the pole search window in MeV.")
    g.add_argument("--plot_zmax", type=float, default=3000.0,
                   help="Upper end of the pole search window in MeV.")
    g.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"),
                   choices=["cuda", "mps", "cpu"],
                   help="Torch device (mps uses float32, others float64); default is "
                        "cuda when available, else cpu.")
    g.add_argument("--no-diag", action="store_true",
                   help="Drop the diagonal (Landau-damping/scattering) terms from the diquark "
                        "ImPi.")
    g.add_argument("--no-mixed", action="store_true",
                   help="Drop the mixed (pair-creation) terms from the diquark ImPi. "
                        "The pion calculator always uses mixed only.")

    g = ap.add_argument_group("output")
    g.add_argument("--save-plot", action="store_true",
                   help="also save the plot as PoleMass_T<Tmin>-<Tmax>_mu<mu>.png "
                        "(off by default: the plot is only shown; the .npz is "
                        "always written)")
    g.add_argument("--save", default=None, metavar="FILE",
                   help="save the plot under this file name instead "
                        "(implies --save-plot). The .npz name is fixed.")
    args = ap.parse_args()

    include_diag = not args.no_diag
    include_mixed = not args.no_mixed

    if args.dT <= 0:
        raise ValueError("--dT must be positive")
    if args.Tmax < args.Tmin:
        raise ValueError("Tmax must be >= Tmin")

    T_values = np.arange(args.Tmin, args.Tmax + 0.5 * args.dT, args.dT)

    print()
    print("=" * 80)
    print("TEMPERATURE SCAN")
    print("=" * 80)
    print(f"T range       : {args.Tmin:g} -> {args.Tmax:g} MeV")
    print(f"dT            : {args.dT:g} MeV")
    print(f"mu            : {args.mu:g} MeV")
    print(f"P             : {args.P:g} MeV")
    print(f"Device        : {args.device}")
    print(f"Polyakov      : {'ON' if args.polyakov else 'OFF'}")
    print(f"Diagonal      : {'ON' if include_diag else 'OFF'}")
    print(f"Mixed         : {'ON' if include_mixed else 'OFF'}")
    print("=" * 80)

    diquark_poles = np.full(len(T_values), np.nan)
    pion_poles = np.full(len(T_values), np.nan)
    sigma_values = np.full(len(T_values), np.nan)
    m0_values = np.full(len(T_values), np.nan)

    def kk_fft(calc, im):
        _, fft_pv = calc._kernel_ffts()
        im_f = torch.fft.rfft(im, n=calc.n_fft, dim=1)
        re = -torch.fft.irfft(
            im_f * fft_pv,
            n=calc.n_fft,
            dim=1,
        )[:, :calc.n_bins]
        return re * calc.dz / np.pi

    def find_pole(z, re, coupling, zmin, zmax):
        mask = (z >= zmin) & (z <= zmax)
        if mask.sum() < 2:
            return np.nan

        z = z[mask]
        re = re[mask]

        denom = 1.0 - 2.0 * coupling * re

        finite = torch.isfinite(denom)
        if finite.sum() < 2:
            return np.nan

        z = z[finite]
        denom = denom[finite]

        sign_change = (
            (denom[:-1] * denom[1:] <= 0.0)
            & torch.isfinite(denom[:-1])
            & torch.isfinite(denom[1:])
        )

        indices = torch.nonzero(sign_change, as_tuple=False).flatten()

        if len(indices) == 0:
            return np.nan

        i = indices[0]

        z1 = z[i]
        z2 = z[i + 1]
        d1 = denom[i]
        d2 = denom[i + 1]

        if d2 == d1:
            pole = z1
        else:
            pole = z1 - d1 * (z2 - z1) / (d2 - d1)

        return float(pole.detach().cpu())

    for it, T in enumerate(T_values):

        print()
        print("=" * 80)
        print(f"T = {T:.3f} MeV   ({it + 1}/{len(T_values)})")
        print("=" * 80)

        # --------------------------------------------------------
        # GAP EQUATIONS
        # --------------------------------------------------------

        point, state = solve_point(
            T,
            args.mu,
            aS=5,
            aV=5,
            aD=5,
            gv=args.gv,
            gd=args.gd,
            T0=args.T0,
            polyakov=args.polyakov,
        )

        sigma = float(point["sigma"])
        m0 = float(point["m0"])

        sigma_values[it] = sigma
        m0_values[it] = m0

        print(f"sigma = {sigma:.8f} MeV")
        print(f"m0    = {m0:.8f} MeV")
        print(f"2(m0+sigma) = {2.0 * (m0 + sigma):.8f} MeV")

        # --------------------------------------------------------
        # POLYAKOV VARIABLES
        # --------------------------------------------------------

        l = state[0]
        lbar = state[1]

        # --------------------------------------------------------
        # COMMON P GRID
        # --------------------------------------------------------

        P_array = torch.tensor(
            [args.P],
            device=args.device,
            dtype=(
                torch.float32
                if args.device == "mps"
                else torch.float64
            ),
        )

        # --------------------------------------------------------
        # DIQUARK CALCULATOR
        # --------------------------------------------------------

        diquark_point = point.copy()
        diquark_point.pop("l", None)
        diquark_point.pop("lbar", None)

        calc = TorchDeltaCalculator(
            device=args.device,
            N_p=args.N_p,
            N_k=args.N_k,
            dz_deposit=args.dz,
            z_deposit_max=args.z_deposit_max,
            include_diag=include_diag,
            include_mixed=include_mixed,
            **diquark_point,
        )

        # --------------------------------------------------------
        # DIQUARK ImPi -> KK -> RePi
        # --------------------------------------------------------

        print("Calculating diquark polarization...")

        z_dep, im_d = calc.im_pi_deposit_grid(
            P_array,
            pair=PAIR,
        )

        re_d = kk_fft(calc, im_d)

        z_np = (
            z_dep.detach()
            .cpu()
            .numpy()
        )

        re_d_np = re_d[0]

        diquark_pole = find_pole(
            z_dep,
            re_d[0],
            calc.Gd,
            args.plot_zmin,
            args.plot_zmax,
        )

        diquark_poles[it] = diquark_pole

        print(
            f"Diquark pole = "
            f"{diquark_pole:.6f} MeV"
            if np.isfinite(diquark_pole)
            else "Diquark pole = not found"
        )

        # --------------------------------------------------------
        # FREE MEMORY BEFORE PION CALCULATION
        # --------------------------------------------------------

        del im_d
        del re_d
        del calc

        if args.device == "cuda":
            torch.cuda.empty_cache()

        # --------------------------------------------------------
        # PION CALCULATOR
        #
        # IMPORTANT:
        #
        # TorchPionCalculator does NOT take fugacities.
        # It takes l and lbar.
        # --------------------------------------------------------

        print("Calculating pion polarization...")

        pion_calc = TorchPionCalculator(
            sigma=sigma,
            omega=point["omega"],
            l=l,
            lbar=lbar,
            Lambda=point["Lambda"],
            Gs=point["Gs"],
            m0=m0,
            T=T,
            mu=args.mu,
            a_S=5,
            a_V=5,
            a_D=5,
            Gd=point.get("Gd", point["Gs"]),
            include_diag=False,
            include_mixed=True,
            device=args.device,
            N_p=args.N_p,
            N_k=args.N_k,
            dz_deposit=args.dz,
            z_deposit_max=args.z_deposit_max,
        )

        # --------------------------------------------------------
        # PION ImPi -> KK -> RePi
        # --------------------------------------------------------

        z_pion, im_pi = pion_calc.im_pi_deposit_grid(
            P_array
        )

        re_pi = kk_fft(
            pion_calc,
            im_pi,
        )

        pion_pole = find_pole(
            z_pion,
            re_pi[0],
            pion_calc.Gs,
            args.plot_zmin,
            args.plot_zmax,
        )

        pion_poles[it] = pion_pole

        print(
            f"Pion pole = "
            f"{pion_pole:.6f} MeV"
            if np.isfinite(pion_pole)
            else "Pion pole = not found"
        )

        # --------------------------------------------------------
        # CLEAN GPU MEMORY
        # --------------------------------------------------------

        del im_pi
        del re_pi
        del pion_calc

        if args.device == "cuda":
            torch.cuda.empty_cache()

    # ============================================================
    # THRESHOLD
    # ============================================================

    threshold = 2.0 * (m0_values + sigma_values)

    # ============================================================
    # SAVE NUMERICAL RESULTS
    # ============================================================

    data_filename = (
        f"poles_T"
        f"{args.Tmin:g}-{args.Tmax:g}"
        f"_mu{args.mu:g}.npz"
    )

    np.savez(
        data_filename,
        T=T_values,
        diquark_pole=diquark_poles,
        pion_pole=pion_poles,
        sigma=sigma_values,
        m0=m0_values,
        threshold=threshold,
    )

    # ============================================================
    # PRINT SUMMARY
    # ============================================================

    print()
    print("=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    print(
        f"{'T [MeV]':>10}"
        f"{'Diquark':>16}"
        f"{'Pion':>16}"
        f"{'2(m0+sigma)':>18}"
    )

    print("-" * 80)

    for i, T in enumerate(T_values):

        d = diquark_poles[i]
        p = pion_poles[i]
        th = threshold[i]

        dstr = f"{d:16.6f}" if np.isfinite(d) else f"{'--':>16}"
        pstr = f"{p:16.6f}" if np.isfinite(p) else f"{'--':>16}"

        print(
            f"{T:10.3f}"
            f"{dstr}"
            f"{pstr}"
            f"{th:18.6f}"
        )

    # ============================================================
    # PLOT
    # ============================================================

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.plot(
        T_values,
        diquark_poles,
        color="tab:blue",
        marker="o",
        markersize=4,
        linewidth=2,
        label=r"Diquark pole: $1-2G_d\,\mathrm{Re}\Pi_D=0$",
    )

    ax.plot(
        T_values,
        pion_poles,
        color="tab:red",
        marker="s",
        markersize=4,
        linewidth=2,
        label=r"Pion pole: $1-2G_s\,\mathrm{Re}\Pi_\pi=0$",
    )

    ax.plot(
        T_values,
        threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=r"$2(m_0+\sigma)$",
    )

    ax.set_xlabel(
        r"$T\ [{\rm MeV}]$",
        fontsize=14,
    )

    ax.set_ylabel(
        r"Pole energy / threshold $[{\rm MeV}]$",
        fontsize=14,
    )

    model = "PNJL" if args.polyakov else "NJL"

    ax.set_title(
        rf"{model}: Diquark and pion poles vs temperature"
        "\n"
        rf"$\mu={args.mu:g}$ MeV, $P={args.P:g}$ MeV",
        fontsize=14,
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        fontsize=10
    )

    fig.tight_layout()

    if args.save_plot or args.save is not None:
        if args.save is None:

            filename = (
                f"PoleMass_T"
                f"{args.Tmin:g}-{args.Tmax:g}"
                f"_mu{args.mu:g}.png"
            )

        else:

            filename = args.save

        fig.savefig(
            filename,
            dpi=180,
            bbox_inches="tight",
        )
    else:
        filename = "(not saved; use --save-plot or --save FILE)"

    print()
    print("=" * 80)
    print(f"Saved plot: {filename}")
    print(f"Saved data: {data_filename}")
    print("=" * 80)

    plt.show()
    plt.close(fig)

    return {
        "T": T_values,
        "diquark_pole": diquark_poles,
        "pion_pole": pion_poles,
        "sigma": sigma_values,
        "m0": m0_values,
        "threshold": threshold,
    }


if __name__ == "__main__":
    results = main()





# def main():
#     import argparse
#     import numpy as np
#     import torch
#     import matplotlib.pyplot as plt

#     PAIR = "12"

#     # ============================================================
#     # ARGUMENTS
#     # ============================================================

#     ap = argparse.ArgumentParser(
#         description="Calculate and plot ImPi(z), RePi(z), and pole conditions."
#     )

#     # Single temperature
#     ap.add_argument("T", type=float)

#     ap.add_argument("--mu", type=float, default=0.0)
#     ap.add_argument("--P", type=float, default=0.0)

#     ap.add_argument("--state", default="5")

#     ap.add_argument("--gv", type=float, default=1e-4)
#     ap.add_argument("--gd", type=float, default=1.0)
#     ap.add_argument("--T0", type=float, default=270.0)

#     ap.add_argument(
#         "--polyakov",
#         action=argparse.BooleanOptionalAction,
#         default=True,
#     )

#     ap.add_argument("--N_p", type=int, default=384)
#     ap.add_argument("--N_k", type=int, default=64)

#     ap.add_argument("--dz", type=float, default=1.0)
#     ap.add_argument("--z_deposit_max", type=float, default=13000.0)

#     # Plot range in z
#     ap.add_argument("--plot_zmin", type=float, default=0.0)
#     ap.add_argument("--plot_zmax", type=float, default=3000.0)

#     ap.add_argument(
#         "--device",
#         default=("cuda" if torch.cuda.is_available() else "cpu"),
#         choices=["cuda", "mps", "cpu"],
#     )

#     ap.add_argument(
#         "--no-diag",
#         action="store_true",
#         help="Disable diagonal terms in the diquark calculation.",
#     )

#     ap.add_argument(
#         "--no-mixed",
#         action="store_true",
#         help="Disable mixed terms.",
#     )

#     ap.add_argument(
#         "--save",
#         default=None,
#         help="Output figure filename.",
#     )

#     args = ap.parse_args()

#     include_diag = not args.no_diag
#     include_mixed = not args.no_mixed

#     T = args.T

#     if T <= 0:
#         raise ValueError("T must be positive.")

#     if args.plot_zmax <= args.plot_zmin:
#         raise ValueError("--plot_zmax must be larger than --plot_zmin.")

#     # ============================================================
#     # HEADER
#     # ============================================================

#     print()
#     print("=" * 90)
#     print("POLARIZATION CALCULATION")
#     print("=" * 90)
#     print(f"T             : {T:g} MeV")
#     print(f"mu            : {args.mu:g} MeV")
#     print(f"P             : {args.P:g} MeV")
#     print(f"Device        : {args.device}")
#     print(f"Polyakov      : {'ON' if args.polyakov else 'OFF'}")
#     print(f"Diagonal      : {'ON' if include_diag else 'OFF'}")
#     print(f"Mixed         : {'ON' if include_mixed else 'OFF'}")
#     print(f"N_p           : {args.N_p}")
#     print(f"N_k           : {args.N_k}")
#     print(f"dz            : {args.dz:g} MeV")
#     print(f"z deposit max : {args.z_deposit_max:g} MeV")
#     print(f"z plot range  : {args.plot_zmin:g} -> {args.plot_zmax:g} MeV")
#     print("=" * 90)

#     # ============================================================
#     # GAP EQUATIONS
#     # ============================================================

#     print()
#     print("Solving gap equations...")

#     point, state = solve_point(
#         T,
#         args.mu,
#         aS=0,
#         aV=0,
#         aD=0,
#         gv=args.gv,
#         gd=args.gd,
#         T0=args.T0,
#         polyakov=args.polyakov,
#     )

#     sigma = float(point["sigma"])
#     omega = float(point["omega"])
#     m0 = float(point["m0"])

#     Lambda = float(point["Lambda"])
#     Gs = float(point["Gs"])

#     Gd = float(point.get("Gd", Gs))

#     print()
#     print("-" * 90)
#     print("GAP SOLUTION")
#     print("-" * 90)

#     print(f"sigma             = {sigma:.10f} MeV")
#     print(f"omega             = {omega:.10f} MeV")
#     print(f"m0                = {m0:.10f} MeV")
#     print(f"Lambda            = {Lambda:.10f} MeV")
#     print(f"Gs                = {Gs:.10e}")
#     print(f"Gd                = {Gd:.10e}")

#     threshold = 2.0 * (m0 + sigma)

#     print(f"2(m0 + sigma)     = {threshold:.10f} MeV")

#     # ============================================================
#     # POLYAKOV VARIABLES
#     # ============================================================

#     l = state[0]
#     lbar = state[1]

#     print()
#     print("-" * 90)
#     print("POLYAKOV VARIABLES")
#     print("-" * 90)

#     print(f"l                 = {l}")
#     print(f"lbar              = {lbar}")

#     # ============================================================
#     # P GRID
#     # ============================================================

#     dtype = (
#         torch.float32
#         if args.device == "mps"
#         else torch.float64
#     )

#     P_array = torch.tensor(
#         [args.P],
#         device=args.device,
#         dtype=dtype,
#     )

#     # ============================================================
#     # DIQUARK CALCULATOR
#     # ============================================================

#     print()
#     print("=" * 90)
#     print("CALCULATING DIQUARK POLARIZATION")
#     print("=" * 90)

#     # point can contain extra entries such as l/lbar.
#     # Explicitly pass only what TorchDeltaCalculator expects.
#     calc = TorchDeltaCalculator(
#         sigma=sigma,
#         omega=omega,
#         fugacities=point["fugacities"],
#         Lambda=Lambda,
#         Gs=Gs,
#         m0=m0,
#         T=T,
#         mu=args.mu,
#         a_S=0,
#         a_V=0,
#         a_D=0,
#         Gd=Gd,
#         include_diag=include_diag,
#         include_mixed=include_mixed,
#         device=args.device,
#         N_p=args.N_p,
#         N_k=args.N_k,
#         dz_deposit=args.dz,
#         z_deposit_max=args.z_deposit_max,
#     )

#     print("Calculating Im Pi_D(z)...")

#     z_d, im_d = calc.im_pi_deposit_grid(
#         P_array,
#         pair=PAIR,
#     )

#     # ------------------------------------------------------------
#     # KK TRANSFORM
#     # ------------------------------------------------------------

#     print("Calculating Re Pi_D(z) using KK relation...")

#     _, fft_pv_d = calc._kernel_ffts()

#     im_d_f = torch.fft.rfft(
#         im_d,
#         n=calc.n_fft,
#         dim=1,
#     )

#     re_d = -torch.fft.irfft(
#         im_d_f * fft_pv_d,
#         n=calc.n_fft,
#         dim=1,
#     )[:, :calc.n_bins] * calc.dz / np.pi

#     # ------------------------------------------------------------
#     # DIQUARK POLE CONDITION
#     #
#     # D_D(z) = 1 - 2 Gd Re Pi_D(z)
#     # ------------------------------------------------------------

#     pole_condition_d = (
#         1.0
#         - 2.0 * Gd * re_d
#     )

#     # ============================================================
#     # PION CALCULATOR
#     # ============================================================

#     print()
#     print("=" * 90)
#     print("CALCULATING PION POLARIZATION")
#     print("=" * 90)

#     pion_calc = TorchPionCalculator(
#         sigma=sigma,
#         omega=omega,
#         l=l,
#         lbar=lbar,
#         Lambda=Lambda,
#         Gs=Gs,
#         m0=m0,
#         T=T,
#         mu=args.mu,
#         a_S=0,
#         a_V=0,
#         a_D=0,
#         Gd=Gd,
#         include_diag=False,
#         include_mixed=True,
#         device=args.device,
#         N_p=args.N_p,
#         N_k=args.N_k,
#         dz_deposit=args.dz,
#         z_deposit_max=args.z_deposit_max,
#     )

#     print("Calculating Im Pi_pi(z)...")

#     z_pi, im_pi = pion_calc.im_pi_deposit_grid(
#         P_array
#     )

#     # ------------------------------------------------------------
#     # KK TRANSFORM
#     # ------------------------------------------------------------

#     print("Calculating Re Pi_pi(z) using KK relation...")

#     _, fft_pv_pi = pion_calc._kernel_ffts()

#     im_pi_f = torch.fft.rfft(
#         im_pi,
#         n=pion_calc.n_fft,
#         dim=1,
#     )

#     re_pi = -torch.fft.irfft(
#         im_pi_f * fft_pv_pi,
#         n=pion_calc.n_fft,
#         dim=1,
#     )[:, :pion_calc.n_bins] * pion_calc.dz / np.pi

#     # ------------------------------------------------------------
#     # PION POLE CONDITION
#     #
#     # D_pi(z) = 1 - 2 Gs Re Pi_pi(z)
#     # ------------------------------------------------------------

#     pole_condition_pi = (
#         1.0
#         - 2.0 * Gs * re_pi
#     )

#     # ============================================================
#     # MOVE TO CPU / NUMPY
#     # ============================================================

#     z_np = z_d.detach().cpu().numpy()

#     im_d_np = im_d[0].detach().cpu().numpy()
#     re_d_np = re_d[0].detach().cpu().numpy()
#     cond_d_np = pole_condition_d[0].detach().cpu().numpy()

#     im_pi_np = im_pi[0].detach().cpu().numpy()
#     re_pi_np = re_pi[0].detach().cpu().numpy()
#     cond_pi_np = pole_condition_pi[0].detach().cpu().numpy()

#     # ============================================================
#     # FIND POLES
#     # ============================================================

#     def find_all_zero_crossings(z, y, zmin, zmax):
#         """
#         Find all linear-interpolated zero crossings of y(z)
#         inside [zmin, zmax].
#         """

#         mask = (
#             np.isfinite(z)
#             & np.isfinite(y)
#             & (z >= zmin)
#             & (z <= zmax)
#         )

#         zc = z[mask]
#         yc = y[mask]

#         if len(zc) < 2:
#             return []

#         poles = []

#         for i in range(len(zc) - 1):

#             y1 = yc[i]
#             y2 = yc[i + 1]

#             if not np.isfinite(y1) or not np.isfinite(y2):
#                 continue

#             # Exact zero
#             if y1 == 0.0:
#                 poles.append(float(zc[i]))
#                 continue

#             # Sign change
#             if y1 * y2 < 0.0:

#                 z1 = zc[i]
#                 z2 = zc[i + 1]

#                 # Linear interpolation
#                 pole = z1 - y1 * (z2 - z1) / (y2 - y1)

#                 poles.append(float(pole))

#         # Remove duplicates
#         unique = []

#         for p in poles:
#             if not unique or abs(p - unique[-1]) > 1e-6:
#                 unique.append(p)

#         return unique

#     diquark_poles = find_all_zero_crossings(
#         z_np,
#         cond_d_np,
#         args.plot_zmin,
#         args.plot_zmax,
#     )

#     pion_poles = find_all_zero_crossings(
#         z_np,
#         cond_pi_np,
#         args.plot_zmin,
#         args.plot_zmax,
#     )

#     # ============================================================
#     # PRINT POLES
#     # ============================================================

#     print()
#     print("=" * 90)
#     print("POLE CONDITIONS")
#     print("=" * 90)

#     print()
#     print("Diquark:")
#     print("    1 - 2 Gd Re Pi_D(z) = 0")

#     if diquark_poles:
#         for i, pole in enumerate(diquark_poles):
#             print(f"    pole {i + 1}: {pole:.8f} MeV")
#     else:
#         print("    No zero crossing found.")

#     print()
#     print("Pion:")
#     print("    1 - 2 Gs Re Pi_pi(z) = 0")

#     if pion_poles:
#         for i, pole in enumerate(pion_poles):
#             print(f"    pole {i + 1}: {pole:.8f} MeV")
#     else:
#         print("    No zero crossing found.")

#     # ============================================================
#     # PLOT MASK
#     # ============================================================

#     plot_mask = (
#         (z_np >= args.plot_zmin)
#         & (z_np <= args.plot_zmax)
#     )

#     z_plot = z_np[plot_mask]

#     im_d_plot = im_d_np[plot_mask]
#     re_d_plot = re_d_np[plot_mask]
#     cond_d_plot = cond_d_np[plot_mask]

#     im_pi_plot = im_pi_np[plot_mask]
#     re_pi_plot = re_pi_np[plot_mask]
#     cond_pi_plot = cond_pi_np[plot_mask]

#     # ============================================================
#     # FIGURE
#     # ============================================================

#     fig, axes = plt.subplots(
#         3,
#         1,
#         figsize=(11, 14),
#         sharex=True,
#     )

#     # ============================================================
#     # PANEL 1: ImPi
#     # ============================================================

#     ax = axes[0]

#     ax.plot(
#         z_plot,
#         im_d_plot,
#         color="tab:blue",
#         linewidth=2,
#         label=r"Diquark $\operatorname{Im}\Pi_D$",
#     )

#     ax.plot(
#         z_plot,
#         im_pi_plot,
#         color="tab:red",
#         linewidth=2,
#         label=r"Pion $\operatorname{Im}\Pi_\pi$",
#     )

#     ax.axvline(
#         threshold,
#         color="black",
#         linestyle="--",
#         linewidth=1.8,
#         label=r"$2(m_0+\sigma)$",
#     )

#     ax.set_ylabel(
#         r"$\operatorname{Im}\Pi(z)$",
#         fontsize=14,
#     )

#     ax.set_title(
#         rf"Polarization at $T={T:g}$ MeV, "
#         rf"$\mu={args.mu:g}$ MeV, $P={args.P:g}$ MeV",
#         fontsize=15,
#     )

#     ax.grid(alpha=0.25)
#     ax.legend(fontsize=10)

#     # ============================================================
#     # PANEL 2: RePi
#     # ============================================================

#     ax = axes[1]

#     ax.plot(
#         z_plot,
#         re_d_plot,
#         color="tab:blue",
#         linewidth=2,
#         label=r"Diquark $\operatorname{Re}\Pi_D$",
#     )

#     ax.plot(
#         z_plot,
#         re_pi_plot,
#         color="tab:red",
#         linewidth=2,
#         label=r"Pion $\operatorname{Re}\Pi_\pi$",
#     )

#     ax.axvline(
#         threshold,
#         color="black",
#         linestyle="--",
#         linewidth=1.8,
#         label=r"$2(m_0+\sigma)$",
#     )

#     ax.set_ylabel(
#         r"$\operatorname{Re}\Pi(z)$",
#         fontsize=14,
#     )

#     ax.grid(alpha=0.25)
#     ax.legend(fontsize=10)

#     # ============================================================
#     # PANEL 3: POLE CONDITION
#     # ============================================================

#     ax = axes[2]

#     ax.plot(
#         z_plot,
#         cond_d_plot,
#         color="tab:blue",
#         linewidth=2,
#         label=r"Diquark: $1-2G_d\operatorname{Re}\Pi_D$",
#     )

#     ax.plot(
#         z_plot,
#         cond_pi_plot,
#         color="tab:red",
#         linewidth=2,
#         label=r"Pion: $1-2G_s\operatorname{Re}\Pi_\pi$",
#     )

#     # Zero = pole condition
#     ax.axhline(
#         0.0,
#         color="black",
#         linewidth=1.5,
#     )

#     ax.axvline(
#         threshold,
#         color="black",
#         linestyle="--",
#         linewidth=1.8,
#         label=r"$2(m_0+\sigma)$",
#     )

#     # ------------------------------------------------------------
#     # Mark diquark poles
#     # ------------------------------------------------------------

#     for pole in diquark_poles:

#         if args.plot_zmin <= pole <= args.plot_zmax:

#             # interpolate condition at pole for plotting
#             ax.axvline(
#                 pole,
#                 color="tab:blue",
#                 linestyle=":",
#                 alpha=0.7,
#             )

#             ax.text(
#                 pole,
#                 0.05,
#                 rf"$D:\ {pole:.1f}$",
#                 color="tab:blue",
#                 rotation=90,
#                 transform=ax.get_xaxis_transform(),
#                 ha="right",
#                 va="bottom",
#                 fontsize=9,
#             )

#     # ------------------------------------------------------------
#     # Mark pion poles
#     # ------------------------------------------------------------

#     for pole in pion_poles:

#         if args.plot_zmin <= pole <= args.plot_zmax:

#             ax.axvline(
#                 pole,
#                 color="tab:red",
#                 linestyle=":",
#                 alpha=0.7,
#             )

#             ax.text(
#                 pole,
#                 0.30,
#                 rf"$\pi:\ {pole:.1f}$",
#                 color="tab:red",
#                 rotation=90,
#                 transform=ax.get_xaxis_transform(),
#                 ha="right",
#                 va="bottom",
#                 fontsize=9,
#             )

#     ax.set_xlabel(
#         r"$z\ [{\rm MeV}]$",
#         fontsize=14,
#     )

#     ax.set_ylabel(
#         r"$1-2G\,\operatorname{Re}\Pi(z)$",
#         fontsize=14,
#     )

#     ax.grid(alpha=0.25)
#     ax.legend(fontsize=10)

#     # ============================================================
#     # FIGURE TITLE
#     # ============================================================

#     model = "PNJL" if args.polyakov else "NJL"

#     fig.suptitle(
#         rf"{model}: Diquark and Pion Polarization"
#         "\n"
#         rf"$T={T:g}$ MeV, "
#         rf"$\mu={args.mu:g}$ MeV, "
#         rf"$P={args.P:g}$ MeV",
#         fontsize=17,
#         y=0.995,
#     )

#     fig.tight_layout(
#         rect=[0, 0, 1, 0.965]
#     )

#     # ============================================================
#     # SAVE
#     # ============================================================

#     if args.save is None:

#         filename = (
#             f"Polarization"
#             f"_T{T:g}"
#             f"_mu{args.mu:g}"
#             f"_P{args.P:g}.png"
#         )

#     else:
#         filename = args.save

#     fig.savefig(
#         filename,
#         dpi=180,
#         bbox_inches="tight",
#     )

#     # ============================================================
#     # SAVE NUMERICAL DATA
#     # ============================================================

#     data_filename = (
#         f"Polarization"
#         f"_T{T:g}"
#         f"_mu{args.mu:g}"
#         f"_P{args.P:g}.npz"
#     )

#     np.savez(
#         data_filename,

#         # Grid
#         z=z_np,

#         # Diquark
#         im_pi_diquark=im_d_np,
#         re_pi_diquark=re_d_np,
#         pole_condition_diquark=cond_d_np,

#         # Pion
#         im_pi_pion=im_pi_np,
#         re_pi_pion=re_pi_np,
#         pole_condition_pion=cond_pi_np,

#         # Gap quantities
#         T=T,
#         mu=args.mu,
#         P=args.P,
#         sigma=sigma,
#         omega=omega,
#         m0=m0,
#         Lambda=Lambda,
#         Gs=Gs,
#         Gd=Gd,

#         # Threshold
#         threshold=threshold,

#         # Pole locations
#         diquark_poles=np.asarray(diquark_poles),
#         pion_poles=np.asarray(pion_poles),
#     )

#     # ============================================================
#     # FINAL OUTPUT
#     # ============================================================

#     print()
#     print("=" * 90)
#     print("SAVED")
#     print("=" * 90)

#     print(f"Figure : {filename}")
#     print(f"Data   : {data_filename}")

#     print()
#     print(f"Threshold 2(m0+sigma) = {threshold:.8f} MeV")

#     print()

#     if diquark_poles:
#         print("Diquark poles:")
#         for pole in diquark_poles:
#             print(f"    {pole:.8f} MeV")
#     else:
#         print("Diquark poles: none found")

#     if pion_poles:
#         print("Pion poles:")
#         for pole in pion_poles:
#             print(f"    {pole:.8f} MeV")
#     else:
#         print("Pion poles: none found")

#     print("=" * 90)

#     plt.show()
#     plt.close(fig)

#     # ============================================================
#     # RETURN EVERYTHING
#     # ============================================================

#     return {
#         "z": z_np,

#         "im_pi_diquark": im_d_np,
#         "re_pi_diquark": re_d_np,
#         "pole_condition_diquark": cond_d_np,

#         "im_pi_pion": im_pi_np,
#         "re_pi_pion": re_pi_np,
#         "pole_condition_pion": cond_pi_np,

#         "diquark_poles": diquark_poles,
#         "pion_poles": pion_poles,

#         "T": T,
#         "mu": args.mu,
#         "P": args.P,

#         "sigma": sigma,
#         "omega": omega,
#         "m0": m0,
#         "Lambda": Lambda,
#         "Gs": Gs,
#         "Gd": Gd,

#         "threshold": threshold,
#     }


# if __name__ == "__main__":
#     results = main()
