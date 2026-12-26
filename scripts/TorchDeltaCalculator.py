"""PyTorch port of the non-local diquark ImPi + phase-shift calculator.

Physics reference: SU2Diquark/NonLocal_Diquark.cpp (inner_integrand_Im_Diquark4,
integrate_function_Diquark4, ImPi_D4) — the GSL implementation validated
against the SU2-NJL student repo.

Technique (following TorchJCalculator_Simple_RC.py from TMQGP_dev): instead of
nested adaptive integration per (z, P) point, exploit that each term of the
integrand is a convolution in z:

    ImPi(z, P) = sum_terms  integral dp dk  W(p, k; P) * Kern(z - Omega(p, k; P))

with a z-independent complex weight W and energy Omega. So:

  1. evaluate W and Omega on fixed Gauss-Legendre (p, k) grids, batched
     over P  ->  tensors of shape (N_P, N_p, N_k);
  2. scatter-add quadrature-weighted Re(W), Im(W) onto a uniform z-deposit
     grid (linear binning)  ->  densities rho(z') per P;
  3. convolve along z with the two kernels (bin-averaged, via FFT):
        K_gamma(f)  = gamma / (gamma^2 + f^2)      pairs with Re(W)
        PV_G(f)     = f / (f^2 + G^2)              pairs with Im(W)
     ->  ImPi on the deposit grid for ALL z and P at once.

The very narrow Lorentzian (width GAMMA_LORENTZ = 1e-5 MeV) that the GSL
code resolves by adaptive subdivision is handled exactly by using the
analytic antiderivative of each kernel over a deposit bin (bin-averaged
kernel), so a ~1 MeV deposit grid suffices. Each (p, k) node is deposited
as a box over its Omega-cell (+/- step functions + cumsum), not as a spike.
Re Pi is obtained on the same grid by an FFT principal-value convolution
(Kramers-Kronig), not by a segment sum.

Everything runs on 'mps', 'cuda', or 'cpu'; float32/complex64 on MPS,
float64/complex128 otherwise (TorchJCalculator convention). Units: MeV for
T, mu, sigma, omega, Lambda, P (= q), z, p; Gs/Gv/Gd in MeV^-2.

Library only (no CLI). What it provides
---------------------------------------
Calculators (one instance = one gap solution / one (T, mu) point):

  TorchPionCalculator         pion channel, real Polyakov-weighted occupations
                              from (l, lbar); coupling 1/(2 Gs).
  TorchSigmaCalculator        sigma channel (pion kinematics, opposite sign of
                              the m_p m_pq term); coupling 1/(2 Gs).
  TorchPionSigmaCalculator    pion + sigma from ONE deposit pass
                              (phase_shift_deposit_grid_pion_sigma); single-
                              channel methods give the pion.
  TorchDiquarkCalculator_NJL  NJL diquark (plain Fermi occupations, eager
                              path); coupling 1/(2 Gd).
  TorchDiquarkDiscontinuityCalculator
                              PNJL diquark with complex fugacities y_i
                              (fugacity pair "12"/"13"/"23"): Pi_1, Pi_2,
                              propagators 1/(4 Gd) - Pi and the discontinuity
                              (disc_diquark_deposit_grid, method="direct" by
                              default = one complex convolution; "kk" = legacy
                              double transform, converges only ~1/z_max).
  TorchDeltaCalculator, TorchDeltaExactCalculator
                              older colour-averaged / complex-Omega diquark
                              variants, kept unchanged for Mass.py,
                              BranchCutPlot.py, bench/resolution studies.

Common constructor arguments (keyword; the dict returned by
torch_thermo_diquark.solve_point / MeanField_Potential.solve_point can be
passed as **point, extra keys are ignored by the meson/diquark calculators):
  sigma, omega, l, lbar (or fugacities), Lambda, Gs, m0, T, mu, a_S, a_V, a_D
                  gap solution, parameter state and form-factor modes
                  (form_factor: 0 none, 1 sharp, 2..5 Lorentzian-type with
                  exponent 20/10/6/4, 6 Gaussian).
  scheme          2 (default): vertex weight F(|relative momentum|)^2;
                  1: F(|leg 1|) F(|leg 2|). The only difference between the
                  schemes (see _ff_legs/_ff_sym). TorchDeltaCalculator_SchemeI
                  provides the same classes with scheme=1 fixed.
  include_diag    include the diagonal (Landau-damping / scattering) terms;
                  the pressure functions pass Landau=... here.
  include_mixed   include the mixed (pair creation/annihilation) terms.
  N_p, N_k        Gauss-Legendre nodes in |p| (two panels split at
                  3*Lambda, 2/3 of the nodes inside) and in cos(theta).
  p_max           radial cut-off (default Lambda for a_S=0, else 10000 MeV).
  dz_deposit      deposit-grid bin width in MeV (default 1.0).
  z_deposit_max   deposit grid covers [-z_deposit_max, z_deposit_max]
                  (default 13000 MeV).
  P_chunk_size    (meson/NJL calculators) number of total momenta P processed
                  per chunk; memory only, no effect on results.
  chunk_size      (discontinuity calculator) same, capped so a chunk stays
                  ~64 x 584 x 90 (P, p, k) nodes.
  device          'cuda', 'mps' (float32) or 'cpu'.

Typical use (see torch_thermo_diquark.Pion_pressure / diquark_pressure):

    calc = TorchPionCalculator(device="cuda", N_p=584, N_k=90,
                               dz_deposit=0.5, scheme=2, include_diag=False,
                               include_mixed=True, **point)
    z, delta = calc.phase_shift_deposit_grid(q_values)   # delta: (N_q, N_z)

Also exported: form_factor, gauss_legendre, gauss_legendre_panels,
fast_fft_len, n_complex, GAMMA_LORENTZ, G_PRINCIPAL, set_torch_compile and
solve_point (forwards to torch_thermo_diquark.solve_point).

torch.compile: on CUDA the elementwise deposit stages (_meson_cells,
_disc_cells) are compiled by default. Environment variable
SU2_TORCH_COMPILE = auto (default; falls back to eager with a warning if
compilation fails) | on (errors propagate) | off, or call
set_torch_compile(mode) at runtime.
"""



def gauss_legendre_panels(edges, n_per_panel, device, dtype):
    """Composite Gauss-Legendre rule over consecutive panels [e0,e1],[e1,e2]...

    edges : sequence of panel boundaries; n_per_panel : int or sequence.
    Returns concatenated (nodes, weights) torch tensors.
    """
    if np.isscalar(n_per_panel):
        n_per_panel = [int(n_per_panel)] * (len(edges) - 1)
    nodes, weights = [], []
    for a, b, n in zip(edges[:-1], edges[1:], n_per_panel):
        x, w = gauss_legendre(float(a), float(b), int(n), device, dtype)
        nodes.append(x)
        weights.append(w)
    return torch.cat(nodes), torch.cat(weights)



import os as _os
import warnings as _warnings

import numpy as np
import torch
from scipy.special import roots_legendre


# Kernel regulators — fixed in the C++ integrand (NonLocal_Diquark.cpp)
GAMMA_LORENTZ = 1e-5   # width of K(f2, gamma) Lorentzian [MeV]
G_PRINCIPAL = 1e-10     # regulator of the principal-value kernel f2/(f2^2+G^2)


def fast_fft_len(n):
    """Smallest even 2^a 3^b 5^c 7^d >= n (cuFFT/pocketfft fast sizes).

    The padded length only has to hold the linear convolution without
    wrap-around (n >= 2*n_bins); a power of two often overshoots by ~25%.
    """
    best = 1 << max(1, (n - 1).bit_length())
    p7 = 1
    while p7 < best:
        p5 = p7
        while p5 < best:
            p3 = p5
            while p3 < best:
                m = p3 * 2  # keep it even
                while m < n:
                    m *= 2
                best = min(best, m)
                p3 *= 3
            p5 *= 5
        p7 *= 7
    return best


def form_factor(a, x, Lambda):
    """Non-local form factor, mode selected by `a` (C++ Form2Factor)."""
    if a == 0:
        return 1
    if a == 1:
        return (x <= Lambda).to(x.dtype)
    exponent = {2: 20, 3: 10, 4: 6, 5: 4, 6: None}[int(a)]
    if exponent is None:  # a == 6: Gaussian
        return torch.exp(-x * x / (Lambda * Lambda))
    return 1.0 / (1.0 + (x / Lambda) ** exponent)


def _check_scheme(scheme):
    """Form-factor routing: 2 = F(relative momentum)^2, 1 = F(leg1) F(leg2)."""
    scheme = int(scheme)
    if scheme not in (1, 2):
        raise ValueError(f"scheme must be 1 or 2, got {scheme!r}")
    return scheme


# ----------------------------------------------------------------------
# Optional torch.compile of the elementwise deposit stages
# ----------------------------------------------------------------------
# SU2_TORCH_COMPILE = auto (default: compile on CUDA, silently fall back to
# eager if torch.compile is unavailable), on (errors propagate), off.
_COMPILE = {"mode": _os.environ.get("SU2_TORCH_COMPILE", "auto").strip().lower(),
            "cache": {}, "failed": False}


def set_torch_compile(mode):
    """Select 'auto', 'on' or 'off' for the fused deposit kernels."""
    _COMPILE["mode"] = str(mode).strip().lower()
    _COMPILE["cache"].clear()
    _COMPILE["failed"] = False


def _compile_active(device):
    mode = _COMPILE["mode"]
    if mode in ("0", "off", "false", "no") or _COMPILE["failed"]:
        return False
    if mode in ("1", "on", "true", "yes"):
        return True
    return str(device).startswith("cuda")


def _call_fused(fn, *args):
    """fn(*args) through torch.compile when active, eager otherwise.

    All physics scalars are passed as 0-d tensors, so a new (T, mu, gap
    solution) reuses the compiled graph; ints/bools/tuples are static
    switches (form-factor modes, scheme, Landau on/off, channels, n_bins)."""
    try:
        compiled = _COMPILE["cache"].get(fn)
        if compiled is None:
            compiled = torch.compile(fn, dynamic=False)
            _COMPILE["cache"][fn] = compiled
        return compiled(*args)
    except Exception as exc:          # e.g. no working Triton/Inductor
        if _COMPILE["mode"] in ("1", "on", "true", "yes"):
            raise
        _COMPILE["failed"] = True
        _warnings.warn(f"torch.compile unavailable ({type(exc).__name__}: "
                       f"{str(exc)[:160]}); using eager deposit kernels")
        return fn(*args)


# ----------------------------------------------------------------------
# Elementwise deposit stages as pure tensor functions: ONE implementation
# used by the calculator methods (eager) and by the compiled path.
# ----------------------------------------------------------------------
def _ff_legs(scheme, a, p, P, k, Lam):
    """Vertex weight for quark legs p, p - P: scheme 2 F(|p - P/2|)^2,
    scheme 1 F(|p|) F(|p - P|). The only difference between the schemes."""
    if scheme == 1:
        return form_factor(a, p, Lam) * form_factor(a, torch.sqrt(p**2 + P**2 - 2*p * P * k), Lam)
    return form_factor(a, torch.sqrt(p**2 + 0.25 * P**2 - p * P * k), Lam)**2


def _ff_sym(scheme, a, p, P, k, Lam):
    """Vertex weight in the symmetric frame (legs p +- P/2): scheme 2 F(|p|)^2,
    scheme 1 F(|p + P/2|) F(|p - P/2|)."""
    if scheme == 1:
        return (form_factor(a, torch.sqrt(p**2 + 0.25 * P**2 + p * P * k), Lam)
                * form_factor(a, torch.sqrt(p**2 + 0.25 * P**2 - p * P * k), Lam))
    return form_factor(a, p, Lam)**2


def _cells(Omega, dz):
    """Omega-cell [lo, hi] of each p-node (midpoints to its p-neighbours)."""
    mid = 0.5 * (Omega[:, 1:, :] + Omega[:, :-1, :])
    lo = torch.cat([Omega[:, :1, :], mid], dim=1)
    hi = torch.cat([mid, Omega[:, -1:, :]], dim=1)
    lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
    # guard zero-width cells only; step+cumsum handles sub-bin boxes exactly
    return lo, torch.maximum(hi, lo + 0.01 * dz)


def _binning(pos, z0, dz, n_bins):
    pos = ((pos - z0) / dz).clamp(0, n_bins - 2)
    idx = pos.floor()
    return idx.long(), pos - idx


def _meson_kinematics(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, scheme):
    """Legs p and p - P. s = (m0, sigma, mu, omega, Lambda, T, l, lbar, z0, dz)."""
    m0, sig, mu, om, Lam = s[0], s[1], s[2], s[3], s[4]
    p = p_nodes[None, :, None]
    k = k_nodes[None, None, :]
    P = P[:, None, None]
    arg_p = p**2
    arg_pq = p**2 + P**2 - 2 * p * P * k
    q_p, q_pq = torch.sqrt(arg_p), torch.sqrt(arg_pq)
    m_p = m0 + sig * form_factor(a_S, q_p, Lam)
    m_pq = m0 + sig * form_factor(a_S, q_pq, Lam)
    mu_p = mu - om * form_factor(a_V, q_p, Lam)
    mu_pq = mu - om * form_factor(a_V, q_pq, Lam)
    E_p = torch.sqrt(arg_p + m_p**2)
    E_pq = torch.sqrt(arg_pq + m_pq**2)
    pp, mm, EE = p**2 - p * P * k, m_p * m_pq, E_p * E_pq
    FF = _ff_legs(scheme, a_S, p, P, k, Lam)
    #2pi/(2pi)^3 * 3 * 2
    quad = (3 * 0.5 * (p**2 / np.pi**2) * FF
            * p_w[None, :, None] * k_w[None, None, :])
    return {'E_p': E_p, 'E_pq': E_pq, 'mu_p': mu_p, 'mu_pq': mu_pq,
            'geom_pion': (pp + mm) / EE, 'geom_sigma': (pp - mm) / EE,
            'quad': quad}


def _meson_dN(kin, T, l, lbar, trivial, include_diag, include_mixed):
    """Polyakov-weighted occupation differences: [(dN, Omega, is_diag)].
    The geometric factor (1 -+ geom) is applied by the caller. Each of the
    four distinct occupations is shared by one diag and one mixed term."""
    Ep, Epq = kin['E_p'], kin['E_pq']
    mup, mupq = kin['mu_p'], kin['mu_pq']

    def occupations(x):
        ex = torch.exp(torch.clamp(-x / T, min=-60.0, max=60.0))
        if trivial:
            return ex**3 / (1.0 + ex**3)
        ex2 = ex * ex
        ex3 = ex2 * ex
        # Quarks carry Phi = l (MeanField_Potential convention:
        # f+ = (l y + 2 lbar y^2 + y^3) / (1 + 3 l y + 3 lbar y^2 + y^3)).
        # n_B = occupations(E - mu) is the quark occupation; n_A at -E - mu
        # gives 1 - (antiquark occupation, l <-> lbar) automatically.
        return (l * ex + 2.0 * lbar * ex2 + ex3) / (
            1.0 + 3 * l * ex + 3 * lbar * ex2 + ex3)

    n_A = occupations(-Ep - mup)
    n_B = occupations(Ep - mup)
    n_C = occupations(-Epq - mupq)
    n_D = occupations(Epq - mupq)
    out = []
    if include_diag:
        out.append((n_A - n_C, Ep - Epq + mup - mupq, True))
        out.append((n_B - n_D, -Ep + Epq + mup - mupq, True))
    if include_mixed:
        out.append((n_A - n_D, Ep + Epq + mup - mupq, False))
        out.append((n_B - n_C, -Ep - Epq + mup - mupq, False))
    return out


def _meson_cells_from_kin(kin, s, trivial, include_diag, include_mixed,
                          channels, n_bins):
    """Binned box edges for the meson channels ('pion', 'sigma'):
    returns (idx, frac, values_channel_1, ...), each (N_P, M)."""
    T, l, lbar, z0, dz = s[5], s[6], s[7], s[8], s[9]
    quad = kin['quad']
    geoms = [kin['geom_' + c] for c in channels]
    positions, vals = [], [[] for _ in channels]
    N_P = None
    for dN, Omega, diag in _meson_dN(kin, T, l, lbar, trivial,
                                     include_diag, include_mixed):
        N_P = Omega.shape[0]
        lo, hi = _cells(Omega, dz)
        q_over_w = quad / (hi - lo)
        positions += [lo, hi]
        for c, g in enumerate(geoms):
            h = q_over_w * (dN * ((1.0 - g) if diag else (1.0 + g)))
            vals[c] += [h, -h]
    pos = torch.cat([x.reshape(N_P, -1) for x in positions], dim=1)
    idx, frac = _binning(pos, z0, dz, n_bins)
    return (idx, frac) + tuple(torch.cat([x.reshape(N_P, -1) for x in v], dim=1)
                               for v in vals)


def _meson_cells(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, scheme, trivial,
                 include_diag, include_mixed, channels, n_bins):
    kin = _meson_kinematics(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, scheme)
    return _meson_cells_from_kin(kin, s, trivial, include_diag, include_mixed,
                                 channels, n_bins)


def _disc_kinematics(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, a_D, scheme):
    """Symmetric frame, legs p +- P/2. s = (m0, sigma, mu, omega, Lambda, ...)."""
    m0, sig, mu, om, Lam = s[0], s[1], s[2], s[3], s[4]
    p = p_nodes[None, :, None]
    k = k_nodes[None, None, :]
    P = P[:, None, None]
    arg_plus = p**2 + 0.25 * P**2 + p * P * k
    arg_minus = p**2 + 0.25 * P**2 - p * P * k
    q_plus, q_minus = torch.sqrt(arg_plus), torch.sqrt(arg_minus)
    m_plus = m0 + sig * form_factor(a_S, q_plus, Lam)
    m_minus = m0 + sig * form_factor(a_S, q_minus, Lam)
    mu_plus = mu - om * form_factor(a_V, q_plus, Lam)
    mu_minus = mu - om * form_factor(a_V, q_minus, Lam)
    E_plus = torch.sqrt(arg_plus + m_plus**2)
    E_minus = torch.sqrt(arg_minus + m_minus**2)
    term_geom = (p**2 - P**2 / 4 + m_plus * m_minus) / (E_plus * E_minus)
    FF = _ff_sym(scheme, a_D, p, P, k, Lam)
    #2pi/(2pi)^3 * 2flavour * 1/2 Nambufactor = 1/4pi^2
    quad = 0.25 * (p**2 / np.pi**2) * FF * p_w[None, :, None] * k_w[None, None, :]
    return {'E_plus': E_plus, 'E_minus': E_minus, 'mu_plus': mu_plus,
            'mu_minus': mu_minus, 'term_geom': term_geom, 'quad': quad}


def _disc_terms(kin, T, ys, clip, include_diag, include_mixed):
    """(Re W, Im W, Omega) per term for complex fugacities ys = ((a1, b1), (a2, b2)),
    in real arithmetic (no complex128 division):
        occupations(x)     = 1/(e^{x/T}/y1 + 1) + 1/(e^{x/T}/y2 + 1)
        occupations_bar(x) = 1/(e^{x/T} y2 + 1) + 1/(e^{x/T} y1 + 1)"""
    Ep, Em = kin['E_plus'], kin['E_minus']
    mup, mum = kin['mu_plus'], kin['mu_minus']
    geom = kin['term_geom']

    def occupations(x):
        # 1/(ex/y + 1) = [a(ex+a) + b^2 + i b ex] / [(ex+a)^2 + b^2]
        ex = torch.exp(torch.clamp(x / T, min=-clip, max=clip))
        re = im = 0.0
        for a, b in ys:
            sa = ex + a
            inv = 1.0 / (sa * sa + b * b)
            re = re + (a * sa + b * b) * inv
            im = im + (b * ex) * inv
        return re, im

    def occupations_bar(x):
        # 1/(ex y + 1) = [1 + a ex - i b ex] / [(1 + a ex)^2 + (b ex)^2]
        ex = torch.exp(torch.clamp(x / T, min=-clip, max=clip))
        re = im = 0.0
        for a, b in ys:
            sa = 1.0 + a * ex
            t = b * ex
            inv = 1.0 / (sa * sa + t * t)
            re = re + sa * inv
            im = im - t * inv
        return re, im

    A_re, A_im = occupations(-Ep + mup)
    B_re, B_im = occupations(Ep + mup)
    C_re, C_im = occupations_bar(-Em - mum)
    D_re, D_im = occupations_bar(Em - mum)
    terms = []
    if include_diag:
        g = 1.0 - geom
        terms.append(((A_re - C_re) * g, (A_im - C_im) * g, Ep - Em - mup - mum))
        terms.append(((B_re - D_re) * g, (B_im - D_im) * g, -Ep + Em - mup - mum))
    if include_mixed:
        g = 1.0 + geom
        terms.append(((A_re - D_re) * g, (A_im - D_im) * g, Ep + Em - mup - mum))
        terms.append(((B_re - C_re) * g, (B_im - C_im) * g, -Ep - Em - mup - mum))
    return terms


def _disc_cells_from_kin(kin, s, clip, include_diag, include_mixed, n_bins):
    """s = (m0, sigma, mu, omega, Lambda, T, y1re, y1im, y2re, y2im, z0, dz).
    Returns (idx, frac, values_re, values_im), each (N_P, M)."""
    T, z0, dz = s[5], s[10], s[11]
    ys = ((s[6], s[7]), (s[8], s[9]))
    quad = kin['quad']
    positions, v_re, v_im = [], [], []
    N_P = None
    for W_re, W_im, Omega in _disc_terms(kin, T, ys, clip, include_diag, include_mixed):
        N_P = Omega.shape[0]
        lo, hi = _cells(Omega, dz)
        q_over_w = quad / (hi - lo)
        h_re, h_im = q_over_w * W_re, q_over_w * W_im
        positions += [lo, hi]
        v_re += [h_re, -h_re]
        v_im += [h_im, -h_im]
    pos = torch.cat([x.reshape(N_P, -1) for x in positions], dim=1)
    idx, frac = _binning(pos, z0, dz, n_bins)
    return (idx, frac, torch.cat([x.reshape(N_P, -1) for x in v_re], dim=1),
            torch.cat([x.reshape(N_P, -1) for x in v_im], dim=1))


def _disc_cells(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, a_D, scheme, clip,
                include_diag, include_mixed, n_bins):
    kin = _disc_kinematics(P, p_nodes, k_nodes, p_w, k_w, s, a_S, a_V, a_D, scheme)
    return _disc_cells_from_kin(kin, s, clip, include_diag, include_mixed, n_bins)


def _scatter_steps(step, idx, frac, values):
    """Linear-binning scatter of box-edge values into step (N_P, n_bins)."""
    step.scatter_add_(1, idx, values * (1 - frac))
    step.scatter_add_(1, idx + 1, values * frac)


def n_complex(x_over_T, y):
    """Fermi occupation with complex fugacity: 1 / (exp(x/T) * y + 1)."""
    ex = torch.exp(torch.clamp(x_over_T, min=-60.0, max=60.0))
    return 1.0 / (ex.to(y.dtype) * y + 1.0)


def gauss_legendre(a, b, n, device, dtype):
    """Gauss-Legendre nodes/weights on [a, b] as torch tensors."""
    x, w = roots_legendre(n)
    nodes = torch.tensor((b - a) / 2 * (x + 1) + a, device=device, dtype=dtype)
    weights = torch.tensor((b - a) / 2 * w, device=device, dtype=dtype)
    return nodes, weights




class TorchPionCalculator: #p+q/2, p-q/2
    """Non-local pion ImPi(z, P) and phase shift delta(z, P), batched over P.

    Quark legs p and p - P. Inputs: gap solution (sigma, omega), Polyakov
    loops (l, lbar) entering the real occupations (l = lbar = 0 selects the
    confined e^{3x} form; l = lbar = 1 gives plain Fermi functions),
    parameter-state constants (Lambda, Gs, m0), T, mu [MeV], form-factor
    modes a_S, a_V (a_D unused here) and scheme 1/2 (see module docstring).
    Main methods: im_pi_deposit_grid, phase_shift_deposit_grid (FFT KK),
    im_pi / re_pi_kk / phase_shift (arbitrary z grid, segment-sum KK).
    """

    def __init__(self, sigma, omega, l, lbar, Lambda, Gs, m0, T, mu,
                 a_S, a_V, a_D, Gv=None, Gd=None,
                 include_diag=False, include_mixed=True,
                 device='mps', N_p=384, N_k=64,
                 p_max=None, dz_deposit=1.0, z_deposit_max=13000.0, P_chunk_size=16,
                 scheme=2, **kwargs):
        # z_deposit_max: |Omega| beyond ~13000 carries FD^2 ~ 1e-8 of the peak
        # weight; boxes fully outside the grid clamp to one bin and cancel
        # exactly, so a tighter domain halves the FFT/cumsum at no cost.

        self.P_chunk_size = P_chunk_size
        self.scheme = _check_scheme(scheme)
        self.device = device
        self.dtype = torch.float32 if device == 'mps' else torch.float64
        self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128

        self.sigma = sigma
        self.omega = omega
        self.l = float(np.real(l)) if l is not None else 0.0
        self.lbar = float(np.real(lbar)) if lbar is not None else 0.0
        self.Lambda = Lambda
        self.Gs = Gs
        self.Gv = Gv if Gv is not None else Gs
        self.Gd = Gd if Gd is not None else Gs
        self.m0 = m0
        self.T = T
        self.mu = mu
        self.a_S, self.a_V, self.a_D = a_S, a_V, a_D
        self.include_diag = include_diag
        self.include_mixed = include_mixed


        # # Radial grid: two Gauss-Legendre panels — the integrand decays like
        # # p^-6 beyond the form-factor scale, so most nodes go below 3*Lambda.
        # p_split = min(3.0 * Lambda, p_max)
        # n_inner = (2 * N_p) // 3
        # p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
        # p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
        # self.p_nodes = torch.cat([p1, p2])
        # self.p_weights = torch.cat([w1, w2])


        if p_max is None:
            p_max = Lambda if self.a_S == 0 else 10000.0


        # Radial grid
        p_split = min(3.0 * Lambda, p_max)
        n_inner = (2 * N_p) // 3

        if p_split >= p_max:
            # Only one interval: [0, Lambda]
            self.p_nodes, self.p_weights = gauss_legendre(
                0.0, p_max, N_p, device, self.dtype
            )
        else:
            p1, w1 = gauss_legendre(
                0.0, p_split, n_inner, device, self.dtype
            )
            p2, w2 = gauss_legendre(
                p_split, p_max, N_p - n_inner, device, self.dtype
            )

            self.p_nodes = torch.cat([p1, p2])
            self.p_weights = torch.cat([w1, w2])



        # Angular grid on [-1, 1]
        self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)

        # Uniform z-deposit grid covering the full range of Omega
        self.dz = dz_deposit
        n_bins = int(2 * z_deposit_max / dz_deposit) + 1
        self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins,
                                        device=device, dtype=self.dtype)
        self.n_bins = n_bins
        # Pad the convolution FFT to a power of two: the natural size
        # 2*n_bins typically has large prime factors (Bluestein, ~10x slower).
        self.n_fft = fast_fft_len(2 * n_bins)

        self._kernels_fft = None  # built lazily (depends only on the grid)
        # Kinematics are fugacity-pair independent: cache per P-grid so the
        # three pair evaluations at fixed (T, mu) share one computation.
        self._kin_cache_key = None
        self._kin_cache = None

    # ------------------------------------------------------------------
    # Kinematics and integrand weight (torch translation of
    # PolarizationKinematicsSym + inner_integrand_Im_Diquark4)
    # ------------------------------------------------------------------
    _fused_channel = "pion"   # meson channel built by the shared kernels

    def _ff_weight_legs(self, a, p, P, k):
        """Vertex weight for quark legs p and p - P (see _ff_legs)."""
        return _ff_legs(self.scheme, a, p, P, k, self.Lambda)

    def _scalars(self):
        """Physics scalars as one tensor (keeps compiled graphs reusable)."""
        return torch.tensor([self.m0, self.sigma, self.mu, self.omega, self.Lambda,
                             self.T, self.l, self.lbar, float(self.z_deposit[0]),
                             self.dz], device=self.device, dtype=self.dtype)


    def _kinematics(self, P):
        """Non-local kinematics on the (P, p, k) grid (legs p and p - P).
        'term_geom' is the geometric factor of this calculator's channel."""
        kin = _meson_kinematics(P, self.p_nodes, self.k_nodes, self.p_weights,
                                self.k_weights, self._scalars(), int(self.a_S),
                                int(self.a_V), self.scheme)
        kin['term_geom'] = kin['geom_' + (self._fused_channel or 'pion')]
        return kin


    def _terms(self, kin, l, lbar):
        """[(W, Omega)] with W = dN (1 -+ geom) for this channel."""
        T = torch.as_tensor(self.T, device=self.device, dtype=self.dtype)
        l_t = torch.as_tensor(l, device=self.device, dtype=self.dtype)
        lbar_t = torch.as_tensor(lbar, device=self.device, dtype=self.dtype)
        geom = kin['term_geom']
        return [(dN * ((1.0 - geom) if diag else (1.0 + geom)), Omega)
                for dN, Omega, diag in _meson_dN(
                    kin, T, l_t, lbar_t, self.l == 0.0 and self.lbar == 0.0,
                    self.include_diag, self.include_mixed)]

    def _meson_cells(self, P, channels):
        """(idx, frac, values per channel) for one P-chunk: compiled when
        active, else eager with the kinematics cached per P-grid."""
        s_ = self._scalars()
        static = (self.l == 0.0 and self.lbar == 0.0, bool(self.include_diag),
                  bool(self.include_mixed), tuple(channels), self.n_bins)
        if _compile_active(self.device):
            return _call_fused(_meson_cells, P, self.p_nodes, self.k_nodes,
                               self.p_weights, self.k_weights, s_, int(self.a_S),
                               int(self.a_V), self.scheme, *static)
        key = tuple(P.tolist())
        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key
        return _meson_cells_from_kin(self._kin_cache, s_, *static)


    def _scatter_linear(self, target, positions, values):
        """Scatter `values` at continuous `positions` with linear binning."""
        pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor()
        frac = pos - idx
        idx = idx.long()
        N_P = target.shape[0]
        idx = idx.reshape(N_P, -1)
        frac = frac.reshape(N_P, -1)
        values = values.reshape(N_P, -1)

        values = values.to(target.dtype)
        frac = frac.to(target.dtype)
        target.scatter_add_(1, idx, values * (1 - frac))
        target.scatter_add_(1, idx + 1, values * frac)

    def _deposit(self, P_array):
        """Deposit quadrature-weighted Re(W), Im(W) as a density on the z grid.

        Each (p, k) node carries integrated weight quad*W concentrated at
        z' = Omega(p, k). Point (spike) deposition would leave gaps between
        nodes that the narrow Lorentzian kernel falls into, so instead each
        node's mass is spread as a BOX over its local Omega-cell — the
        interval between the midpoints to its p-neighbours (at fixed k).
        Boxes are accumulated as +/- step functions and turned into a
        density with a cumulative sum: exact piecewise-constant density
        for any bin size, with resolution automatically matching the
        quadrature resolution.

        Returns rho_re, rho_im of shape (N_P, n_bins) — mass per bin.
        """
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P = len(P)
        if self._fused_channel is not None:      # pion / sigma: shared kernels
            idx, frac, val = self._meson_cells(P, (self._fused_channel,))
            step = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
            _scatter_steps(step, idx, frac, val)
            return torch.cumsum(step, dim=1) * self.dz

        # subclasses with their own _kinematics/_terms (NJL diquark)
        # exact grid key: (length, endpoints) alone could reuse kinematics
        # cached for a different grid with the same ends
        key = tuple(P.tolist())
        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key
        kin = self._kin_cache
        quad = kin['quad']  # (1, N_p, N_k), broadcasts against W


        step = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)

        # Collect box edges (+height at lo, -height at hi) from all terms,
        # then scatter once — fewer GPU kernel launches than per-term scatters.
        positions, values = [], []
        for W, Omega in self._terms(kin, self.l, self.lbar):
            # Omega-cell of each p-node: midpoints to neighbours along p
            mid = 0.5 * (Omega[:, 1:, :] + Omega[:, :-1, :])
            lo = torch.cat([Omega[:, :1, :], mid], dim=1)
            hi = torch.cat([mid, Omega[:, -1:, :]], dim=1)
            lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
            # guard zero-width cells only; the step+cumsum deposition handles
            # boxes narrower than a bin exactly (no need to widen them)
            hi = torch.maximum(hi, lo + 0.01 * self.dz)

            height = (quad * W) / (hi - lo)

            positions += [lo, hi]
            values += [height, -height]

        pos = torch.cat([p.reshape(N_P, -1) for p in positions], dim=1)
        self._scatter_linear(step, pos,
                             torch.cat([v.reshape(N_P, -1) for v in values], dim=1))

        # cumulative sum of steps -> density; x bin width -> mass per bin
        rho = torch.cumsum(step, dim=1) * self.dz
        return rho

    def _kernel_ffts(self):
        """FFTs of the bin-averaged kernels on the (padded) deposit grid.

        Bin averaging uses each kernel's antiderivative, so the 0.01-MeV
        Lorentzian is integrated exactly regardless of the bin width:
            K_gamma:  d/df [ atan(f/gamma) ]
            PV_G:     d/df [ 0.5 * ln(f^2 + G^2) ]
        """
        if self._kernels_fft is not None:
            return self._kernels_fft

        n_fft = self.n_fft
        # Signed distances z - z' for the linear convolution, wrapped layout
        # (only |j| < n_bins is ever touched by the convolution below)
        j = torch.arange(n_fft, device=self.device, dtype=self.dtype)
        f = torch.where(j < n_fft // 2, j, j - n_fft) * self.dz

        half = self.dz / 2
        k_lorentz = (torch.atan((f + half) / GAMMA_LORENTZ)
                     - torch.atan((f - half) / GAMMA_LORENTZ)) / self.dz
        

        k_pv = 0.5 * (
            torch.log((f + half)**2 + G_PRINCIPAL**2)
            - torch.log((f - half)**2 + G_PRINCIPAL**2)
        ) / self.dz

        self._kernels_fft = (torch.fft.rfft(k_lorentz), torch.fft.rfft(k_pv)
                             )
        return self._kernels_fft

    # def im_pi_deposit_grid(self, P_array):
    #     """ImPi on the full deposit grid: returns (z_deposit, ImPi (N_P, n_bins))."""
    #     rho = self._deposit(P_array)
    #     fft_lorentz, fft_pv = self._kernel_ffts()

    #     n_fft = self.n_fft
    #     rho_f = torch.fft.rfft(rho, n=n_fft, dim=1)

    #     conv = torch.fft.irfft(rho_f * fft_lorentz ,
    #                            n=n_fft, dim=1)[:, :self.n_bins]
    #     # I(z_n) = sum_m rho_bin[m] * mean_bin(K)(z_n - z_m): rho_bin is mass
    #     # per bin and the bin-averaged kernels carry the 1/dz, so `conv` IS
    #     # the integral — no extra bin-width factor.
    #     return self.z_deposit, conv


    def im_pi_deposit_grid(self, P_array):
        """ImPi on the full deposit grid, using P-chunking."""

        P = torch.as_tensor(
            P_array,
            device=self.device,
            dtype=self.dtype
        )

        fft_lorentz, _ = self._kernel_ffts()

        n_fft = self.n_fft
        chunk_size = self.P_chunk_size

        results = []

        for start in range(0, len(P), chunk_size):

            P_chunk = P[start:start + chunk_size]

            # Deposit only this P chunk
            rho = self._deposit(P_chunk)

            # FFT convolution
            rho_f = torch.fft.rfft(
                rho,
                n=n_fft,
                dim=1
            )

            conv = torch.fft.irfft(
                rho_f * fft_lorentz,
                n=n_fft,
                dim=1
            )[:, :self.n_bins]

            results.append(conv)

            # Release intermediate references
            del rho, rho_f, conv

        im_pi = torch.cat(results, dim=0)

        return self.z_deposit, im_pi


    def im_pi(self, z_grid, P_array):
        """ImPi(z, P): (N_P, N_z) tensor at the requested z points."""
        z_dep, im_dep = self.im_pi_deposit_grid(P_array)
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        pos = ((z - z_dep[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]
        return im_dep[:, idx] * (1 - frac) + im_dep[:, idx + 1] * frac

    # ------------------------------------------------------------------
    # Kramers-Kronig + phase shift (same formulas as scripts/plot_phaseshift_q0.py)
    # ------------------------------------------------------------------

    def re_pi_kk(self, z_grid, im_pi):
        """Piecewise-linear Kramers-Kronig transform of ImPi on z_grid.

        im_pi: (N_P, N_z). Returns RePi of the same shape. Identical segment
        formula to the C++/reference implementation, vectorized:
        for every eval point z_i and segment [z_j, z_{j+1}] with linear ImPi.
        """
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        # Knot nudge must survive the dtype's resolution at |z| ~ 1e4
        # (1e-9 underflows in float32: z + eps == z would give log(0) below).
        eps = 1e-9 if self.dtype == torch.float64 else 1e-2

        dz_seg = z[1:] - z[:-1]                       # (N_seg,)
        slope = (im_pi[:, 1:] - im_pi[:, :-1]) / dz_seg  # (N_P, N_seg)
        offset = im_pi[:, :-1]                        # (N_P, N_seg)

        # Nudge eval points sitting exactly on a knot (as in the reference)
        on_knot = torch.isclose(z[:, None], z[None, :], atol=eps).any(dim=1)
        z_safe = torch.where(on_knot, z + eps, z)

        # log |(z_j+1 - z) / (z_j - z)| for all (eval, segment) pairs
        d_right = z[None, 1:] - z_safe[:, None]       # (N_z, N_seg)
        d_left = z[None, :-1] - z_safe[:, None]
        log_ratio = torch.log(torch.abs(d_right / d_left))

        # ReKK_i = sum_j [ slope_j*dz_j + (offset_j + slope_j*(z_i - z_j)) * log_ratio_ij ] / pi
        # Expanded into three matmuls so no (N_P, N_z, N_seg) tensor is built:
        #   sum_j (offset_j - slope_j z_j) L_ij  +  z_i * sum_j slope_j L_ij
        base = (slope * dz_seg).sum(dim=1)            # (N_P,)
        const_part = (offset - slope * z[None, :-1]) @ log_ratio.T   # (N_P, N_z)
        lin_part = (slope @ log_ratio.T) * z_safe[None, :]           # (N_P, N_z)
        re_kk = (base[:, None] + const_part + lin_part) / np.pi
        return re_kk

    def phase_shift(self, z_grid, P_array):
        """delta(z, P) = -atan2(-ImPi, 1/(2 Gs) - RePi_KK): (N_P, N_z) tensor."""
        im = self.im_pi(z_grid, P_array)
        re = self.re_pi_kk(z_grid, im)
        return -torch.atan2(-im, 1.0 / (2.0 * self.Gs) - re)

    # def phase_shift_deposit_grid(self, P_array, z_window=None):
    #     """delta(z, P) on the full 1-MeV deposit grid, KK via FFT.

    #     The Kramers-Kronig transform IS a principal-value convolution,
    #         RePi(z) = (1/pi) PV int dz' ImPi(z') / (z' - z)
    #                 = -(1/pi) (ImPi * K_PV)(z),
    #     so on the uniform deposit grid it reuses the same bin-averaged PV
    #     kernel as the ImPi construction — no sparse-grid segment sum, no
    #     interpolation loss. This is both more accurate and cheaper than
    #     re_pi_kk on a coarse output grid.

    #     z_window : optionally zero ImPi outside |z| <= z_window before the
    #     transform, to mimic the reference pipeline's finite KK range.

    #     Returns (z_deposit, delta) with delta of shape (N_P, n_bins).
    #     """
    #     z_dep, im = self.im_pi_deposit_grid(P_array)
    #     if z_window is not None:
    #         im = torch.where(z_dep.abs()[None, :] <= z_window,
    #                          im, torch.zeros_like(im))
    #     _, fft_pv = self._kernel_ffts()
    #     im_f = torch.fft.rfft(im, n=self.n_fft, dim=1)
    #     # ImPi here is a FUNCTION on the grid (not mass-per-bin), so the
    #     # quadrature carries an explicit dz: int ImPi K dz' ~ sum ImPi K_bar dz.
    #     re_kk = -torch.fft.irfft(im_f * fft_pv, n=self.n_fft,
    #                              dim=1)[:, :self.n_bins] * self.dz / np.pi
    #     delta = -torch.atan2(-im, 1.0 / (2.0 * self.Gs) - re_kk)
    #     return z_dep, delta

    def phase_shift_deposit_grid(self, P_array, z_window=None):

        z_dep, im = self.im_pi_deposit_grid(P_array)

        if z_window is not None:
            im = torch.where(
                z_dep.abs()[None, :] <= z_window,
                im,
                torch.zeros_like(im)
            )

        _, fft_pv = self._kernel_ffts()

        chunk_size = self.P_chunk_size

        re_results = []

        for start in range(0, im.shape[0], chunk_size):

            im_chunk = im[start:start + chunk_size]

            im_f = torch.fft.rfft(
                im_chunk,
                n=self.n_fft,
                dim=1
            )

            re_kk = -torch.fft.irfft(
                im_f * fft_pv,
                n=self.n_fft,
                dim=1
            )[:, :self.n_bins] * self.dz / np.pi

            re_results.append(re_kk)

            del im_chunk, im_f, re_kk

        re_kk = torch.cat(re_results, dim=0)

        delta = -torch.atan2(
            -im,
            1.0 / (2.0 * self.Gs) - re_kk
        )

        return z_dep, delta














# NJL only
class TorchSigmaCalculator(TorchPionCalculator): #(p, p - q)
    """Sigma channel: pion kinematics with geom = (p.p' - m_p m_pq)/(E_p E_pq)."""
    _fused_channel = "sigma"



class _PionSigmaMixin:
    """Pion and sigma phase shifts from ONE pass over the (P, p, k) grid.

    The two channels differ only in the sign of the m_p*m_pq term of the
    geometric factor,
        geom_pion  = (p.p' + m_p m_pq) / (E_p E_pq)
        geom_sigma = (p.p' - m_p m_pq) / (E_p E_pq),
    so energies, occupations, deposit positions (Omega-cells), binning
    indices and quadrature weights are computed once and shared; only the
    box heights, cumsum, FFTs and KK transform are done per channel (batched
    together). Both channels use the scalar coupling 1/(2 Gs), like the
    separate Pion/Sigma calculators.

    Subclasses provide `_kinematics` returning the usual keys plus
    'geom_sigma' ('term_geom' is the pion factor, so every inherited
    single-channel method still gives the pion result).
    """

    def _deposit_pion_sigma(self, P):
        """Mass-per-bin densities for both channels: (2, N_P, n_bins)."""
        N_P = len(P)
        idx, frac, v_pi, v_sig = self._meson_cells(P, ("pion", "sigma"))
        step = torch.zeros(2, N_P, self.n_bins, device=self.device, dtype=self.dtype)
        _scatter_steps(step[0], idx, frac, v_pi)
        _scatter_steps(step[1], idx, frac, v_sig)
        del idx, frac, v_pi, v_sig
        return torch.cumsum(step, dim=2) * self.dz


    @torch.no_grad()
    def phase_shift_deposit_grid_pion_sigma(self, P_array, z_window=None,
                                            chunk_size=None):
        """(z_deposit, delta_pion, delta_sigma), each delta (N_P, n_bins).

        Identical to running the separate Pion and Sigma calculators'
        phase_shift_deposit_grid (FFT Kramers-Kronig on the deposit grid).
        """
        P_all = torch.atleast_1d(torch.as_tensor(P_array, device=self.device,
                                                 dtype=self.dtype))
        N = len(P_all)
        if chunk_size is None:
            chunk_size = getattr(self, 'P_chunk_size', 16)
        fft_lorentz, fft_pv = self._kernel_ffts()
        n_fft, n_bins = self.n_fft, self.n_bins
        inv_2G = 1.0 / (2.0 * self.Gs)
        if z_window is not None:
            window = self.z_deposit.abs()[None, :] <= z_window

        d_pi = torch.empty(N, n_bins, device=self.device, dtype=self.dtype)
        d_sig = torch.empty(N, n_bins, device=self.device, dtype=self.dtype)
        for i in range(0, N, chunk_size):
            P = P_all[i:i + chunk_size]
            n = len(P)
            rho = self._deposit_pion_sigma(P).reshape(2 * n, n_bins)
            im = torch.fft.irfft(torch.fft.rfft(rho, n=n_fft, dim=1) * fft_lorentz,
                                 n=n_fft, dim=1)[:, :n_bins]
            del rho
            if z_window is not None:
                im = torch.where(window, im, torch.zeros_like(im))
            re = -torch.fft.irfft(torch.fft.rfft(im, n=n_fft, dim=1) * fft_pv,
                                  n=n_fft, dim=1)[:, :n_bins] * self.dz / np.pi
            delta = -torch.atan2(-im, inv_2G - re)
            d_pi[i:i + n] = delta[:n]
            d_sig[i:i + n] = delta[n:]
            del im, re, delta
        return self.z_deposit, d_pi, d_sig


class TorchPionSigmaCalculator(_PionSigmaMixin, TorchPionCalculator):
    """Pion + sigma in one pass (see _PionSigmaMixin); single-channel
    methods inherited from TorchPionCalculator give the pion."""
    _fused_channel = "pion"





class TorchDiquarkCalculator_NJL(TorchPionCalculator): #(p, p - q)
    """NJL diquark (real occupations): own _kinematics/_terms, eager path.

    Memory optimized with P-chunking to prevent CUDA/MPS OOM at large N_p.
    """
    _fused_channel = None

    def _kinematics(self, P):
        """Non-local kinematics on the (P, p, k) grid."""
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]
        arg_p = p**2
        arg_pq = p**2 + P**2 - 2 * p * P * k
        q_p = torch.sqrt(arg_p)
        q_pq = torch.sqrt(arg_pq)
        m_p = self.m0 + self.sigma * form_factor(self.a_S, q_p, self.Lambda)
        m_pq = self.m0 + self.sigma * form_factor(self.a_S, q_pq, self.Lambda)
        mu_p = self.mu - self.omega * form_factor(self.a_V, q_p, self.Lambda)
        mu_pq = self.mu - self.omega * form_factor(self.a_V, q_pq, self.Lambda)
        E_p = torch.sqrt(arg_p + m_p**2)
        E_pq = torch.sqrt(arg_pq + m_pq**2)
        term_geom = (p**2 - p * P * k + m_p * m_pq) / (E_p * E_pq)
        FF = self._ff_weight_legs(self.a_D, p, P, k)
            #2pi/(2pi)^3 * 2 *2 = 4pi/(8 pi^3) = 1/(2pi^2)   color factor
        quad = ((p**2 / np.pi**2) * FF
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])
        return {
            'E_p': E_p, 'E_pq': E_pq,
            'mu_p': mu_p, 'mu_pq': mu_pq,
            'term_geom': term_geom, 'quad': quad,
        }

    def _terms(self, kin, l=None, lbar=None):
        """The four (diag/mixed) terms."""
        T = self.T
        Ep, Em = kin['E_p'], kin['E_pq']
        mup, mum = kin['mu_p'], kin['mu_pq']
        geom = kin['term_geom']

        def n_F(x):
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0))
            return 1.0 / (ex + 1.0)
        
        n_A = n_F(-Ep + mup)
        n_B = n_F(Ep + mup)
        n_C = n_F(-Em - mum)
        n_D = n_F(Em - mum)

        terms = []
        if self.include_diag:
            g_minus = 1.0 - geom
            terms.append(((n_A - n_C) * g_minus, Ep - Em - mup - mum))
            terms.append(((n_B - n_D) * g_minus, -Ep + Em - mup - mum))
        if self.include_mixed:
            g_plus = 1.0 + geom
            terms.append(((n_A - n_D) * g_plus, Ep + Em - mup - mum))
            terms.append(((n_B - n_C) * g_plus, -Ep - Em - mup - mum))
        return terms



    def phase_shift(self, z_grid, P_array):
        """delta(z, P) = -atan2(-ImPi, 1/(2 Gd) - RePi_KK): (N_P, N_z) tensor."""
        im = self.im_pi(z_grid, P_array)
        re = self.re_pi_kk(z_grid, im)
        return -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re)

    def phase_shift_deposit_grid(self, P_array, z_window=None):

        z_dep, im = self.im_pi_deposit_grid(P_array)
        if z_window is not None:
            im = torch.where(z_dep.abs()[None, :] <= z_window,
                             im, torch.zeros_like(im))
        _, fft_pv = self._kernel_ffts()
        im_f = torch.fft.rfft(im, n=self.n_fft, dim=1)
        # ImPi here is a FUNCTION on the grid (not mass-per-bin), so the
        # quadrature carries an explicit dz: int ImPi K dz' ~ sum ImPi K_bar dz.
        re_kk = -torch.fft.irfft(im_f * fft_pv, n=self.n_fft,
                                 dim=1)[:, :self.n_bins] * self.dz / np.pi
        delta = -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re_kk)
        return z_dep, delta






# Color-Averagine Approximation
class TorchDeltaCalculator: #(p, p - q)
    """Non-local 0diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Memory optimized with P-chunking to prevent CUDA/MPS OOM at large N_p.
    """

    def __init__(self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
                 a_S, a_V, a_D, Gd=None,
                 include_diag=True, include_mixed=True,
                 device='mps', N_p=384, N_k=64,
                 p_max=None, dz_deposit=1.0, z_deposit_max=13000.0,
                 chunk_size=8):
        self.device = device
        self.dtype = torch.float32 if device == 'mps' else torch.float64
        self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128
        self.sigma = sigma
        self.omega = omega
        # fugacities = Polyakov-loop eigenvalues x_a (mean = l, the quark
        # convention of MeanField_Potential.roots(l, lbar)). The occupation
        # formulas below give quark legs fugacity 1/y, so store y = 1/x_a.
        self.y = [1.0 / complex(v) for v in fugacities]
        self.Lambda = Lambda
        self.Gd = Gd if Gd is not None else Gs
        self.m0 = m0
        self.T = T
        self.mu = mu
        self.a_S, self.a_V, self.a_D = a_S, a_V, a_D
        self.include_diag = include_diag
        self.include_mixed = include_mixed
        self.chunk_size = chunk_size
        if p_max is None:
            p_max = Lambda if self.a_S == 0 else 10000.0
        p_split = min(3.0 * Lambda, p_max)
        n_inner = (2 * N_p) // 3
        if p_split >= p_max:
            self.p_nodes, self.p_weights = gauss_legendre(0.0, p_max, N_p, device, self.dtype)
        else:
            p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
            p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
            self.p_nodes = torch.cat([p1, p2])
            self.p_weights = torch.cat([w1, w2])
        self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)
        self.dz = dz_deposit
        n_bins = int(2 * z_deposit_max / dz_deposit) + 1
        self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins, device=device, dtype=self.dtype)
        self.n_bins = n_bins
        self.n_fft = fast_fft_len(2 * n_bins)
        self._kernels_fft = None
        self._kin_cache_key = None
        self._kin_cache = None

    def _kinematics(self, P):
        """Non-local kinematics on the (P, p, k) grid."""
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]
        arg_p = p**2
        arg_pq = p**2 + P**2 - 2 * p * P * k
        q_p = torch.sqrt(arg_p)
        q_pq = torch.sqrt(arg_pq)
        m_p = self.m0 + self.sigma * form_factor(self.a_S, q_p, self.Lambda)
        m_pq = self.m0 + self.sigma * form_factor(self.a_S, q_pq, self.Lambda)
        mu_p = self.mu - self.omega * form_factor(self.a_V, q_p, self.Lambda)
        mu_pq = self.mu - self.omega * form_factor(self.a_V, q_pq, self.Lambda)
        E_p = torch.sqrt(arg_p + m_p**2)
        E_pq = torch.sqrt(arg_pq + m_pq**2)
        term_geom = (p**2 - p * P * k + m_p * m_pq) / (E_p * E_pq)
        FD = form_factor(self.a_D, torch.sqrt(p**2 + 0.25*P * P - p * P * k ) , self.Lambda)
            #2pi/(2pi)^3 * 2 = 4pi/(8 pi^3) = 1/(2pi^2)   color factor
        quad = (0.5 * (p**2 / np.pi**2) * FD**2
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])
        return {
            'E_p': E_p, 'E_pq': E_pq,
            'mu_p': mu_p, 'mu_pq': mu_pq,
            'term_geom': term_geom, 'quad': quad,
        }

    def _terms(self, kin, y1, y2):
        """The four (diag/mixed) terms."""
        T = self.T
        Ep, Em = kin['E_p'], kin['E_pq']
        mup, mum = kin['mu_p'], kin['mu_pq']
        geom = kin['term_geom']
        y1_t = torch.tensor(y1, device=self.device, dtype=self.complex_dtype)
        y2_t = torch.tensor(y2, device=self.device, dtype=self.complex_dtype)
        def occupations(x):
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return 1.0 / (ex / y1_t + 1.0) + 1.0 / (ex / y2_t + 1.0)
        def occupations_bar(x):
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return 1.0 / (ex * y2_t + 1.0) + 1.0 / (ex * y1_t + 1.0)
        terms = []
        if self.include_diag:
            W = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
            terms.append((W, Ep - Em - mup - mum))
            W = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
            terms.append((W, -Ep + Em - mup - mum))
        if self.include_mixed:
            W = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
            terms.append((W, Ep + Em - mup - mum))
            W = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
            terms.append((W, -Ep - Em - mup - mum))
        return terms

    def _scatter_linear(self, target, positions, values):
        """Scatter `values` at continuous `positions` with linear binning."""
        pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor()
        frac = pos - idx
        idx = idx.long()
        N_P = target.shape[0]
        idx = idx.reshape(N_P, -1)
        frac = frac.reshape(N_P, -1)
        values = values.reshape(N_P, -1)
        target.scatter_add_(1, idx, values * (1 - frac))
        target.scatter_add_(1, idx + 1, values * frac)

    def _deposit(self, P_array, pair):
        """Deposit quadrature-weighted Re(W), Im(W) as a density on the z grid."""
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P = len(P)
        # exact grid key: (length, endpoints) alone could reuse kinematics
        # cached for a different grid with the same ends
        key = tuple(P.tolist())
        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key
        kin = self._kin_cache
        quad = kin['quad']
        y1 = self.y[int(pair[0]) - 1]
        y2 = self.y[int(pair[1]) - 1]
        step_re = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
        step_im = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
        positions, values_re, values_im = [], [], []
        for W, Omega in self._terms(kin, y1, y2):
            mid = 0.5 * (Omega[:, 1:, :] + Omega[:, :-1, :])
            lo = torch.cat([Omega[:, :1, :], mid], dim=1)
            hi = torch.cat([mid, Omega[:, -1:, :]], dim=1)
            lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
            hi = torch.maximum(hi, lo + 0.01 * self.dz)
            height_re = (quad * W.real) / (hi - lo)
            height_im = (quad * W.imag) / (hi - lo)
            positions += [lo, hi]
            values_re += [height_re, -height_re]
            values_im += [height_im, -height_im]
        pos = torch.cat([p.reshape(N_P, -1) for p in positions], dim=1)
        self._scatter_linear(step_re, pos, torch.cat([v.reshape(N_P, -1) for v in values_re], dim=1))
        self._scatter_linear(step_im, pos, torch.cat([v.reshape(N_P, -1) for v in values_im], dim=1))
        rho_re = torch.cumsum(step_re, dim=1) * self.dz
        rho_im = torch.cumsum(step_im, dim=1) * self.dz
        return rho_re, rho_im

    def _kernel_ffts(self):
        """FFTs of the bin-averaged kernels on the (padded) deposit grid."""
        if self._kernels_fft is not None:
            return self._kernels_fft
        n_fft = self.n_fft
        j = torch.arange(n_fft, device=self.device, dtype=self.dtype)
        f = torch.where(j < n_fft // 2, j, j - n_fft) * self.dz
        half = self.dz / 2
        k_lorentz = (torch.atan((f + half) / GAMMA_LORENTZ) - torch.atan((f - half) / GAMMA_LORENTZ)) / self.dz
        k_pv = 0.5 * (torch.log((f + half)**2 + G_PRINCIPAL**2) - torch.log((f - half)**2 + G_PRINCIPAL**2)) / self.dz
        self._kernels_fft = (torch.fft.rfft(k_lorentz), torch.fft.rfft(k_pv))
        return self._kernels_fft

    def im_pi_deposit_grid(self, P_array, pair="12"):
        """ImPi on the full deposit grid with automatic P-chunking to prevent OOM."""
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P = len(P)
        chunk_size = self.chunk_size
        fft_lorentz, fft_pv = self._kernel_ffts()
        n_fft = self.n_fft
        if chunk_size is None or N_P <= chunk_size:
            rho_re, rho_im = self._deposit(P, pair)
            rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
            rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)
            conv = torch.fft.irfft(rho_re_f * fft_lorentz + rho_im_f * fft_pv, n=n_fft, dim=1)[:, :self.n_bins]
            return self.z_deposit, conv
        conv = torch.empty(N_P, self.n_bins, device=self.device, dtype=self.dtype)
        for i in range(0, N_P, chunk_size):
            P_chunk = P[i:i + chunk_size]
            rho_re, rho_im = self._deposit(P_chunk, pair)
            rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
            rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)
            conv_chunk = torch.fft.irfft(rho_re_f * fft_lorentz + rho_im_f * fft_pv, n=n_fft, dim=1)[:, :self.n_bins]
            conv[i:i + len(P_chunk)] = conv_chunk
        return self.z_deposit, conv

    def im_pi(self, z_grid, P_array, pair="12"):
        """ImPi(z, P): (N_P, N_z) tensor at the requested z points."""
        z_dep, im_dep = self.im_pi_deposit_grid(P_array, pair)
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        pos = ((z - z_dep[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]
        return im_dep[:, idx] * (1 - frac) + im_dep[:, idx + 1] * frac

    def re_pi_kk(self, z_grid, im_pi):
        """Piecewise-linear Kramers-Kronig transform of ImPi on z_grid."""
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        eps = 1e-9 if self.dtype == torch.float64 else 1e-2
        dz_seg = z[1:] - z[:-1]
        slope = (im_pi[:, 1:] - im_pi[:, :-1]) / dz_seg
        offset = im_pi[:, :-1]
        on_knot = torch.isclose(z[:, None], z[None, :], atol=eps).any(dim=1)
        z_safe = torch.where(on_knot, z + eps, z)
        d_right = z[None, 1:] - z_safe[:, None]
        d_left = z[None, :-1] - z_safe[:, None]
        log_ratio = torch.log(torch.abs(d_right / d_left))
        base = (slope * dz_seg).sum(dim=1)
        const_part = (offset - slope * z[None, :-1]) @ log_ratio.T
        lin_part = (slope @ log_ratio.T) * z_safe[None, :]
        re_kk = (base[:, None] + const_part + lin_part) / np.pi
        return re_kk

    def phase_shift(self, z_grid, P_array, pair="12"):
        """delta(z, P) = -atan2(-ImPi, 1/(2 Gd) - RePi_KK): (N_P, N_z) tensor."""
        im = self.im_pi(z_grid, P_array, pair)
        re = self.re_pi_kk(z_grid, im)
        return -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re)

    def phase_shift_deposit_grid(self, P_array, pair="12", z_window=None):
        """delta(z, P) on the full 1-MeV deposit grid, KK via FFT with chunking support."""
        z_dep, im = self.im_pi_deposit_grid(P_array, pair)
        if z_window is not None:
            im = torch.where(z_dep.abs()[None, :] <= z_window, im, torch.zeros_like(im))
        _, fft_pv = self._kernel_ffts()
        im_f = torch.fft.rfft(im, n=self.n_fft, dim=1)
        re_kk = -torch.fft.irfft(im_f * fft_pv, n=self.n_fft, dim=1)[:, :self.n_bins] * self.dz / np.pi
        delta = -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re_kk)
        return z_dep, delta
































class TorchDeltaExactCalculator:
    """Non-local diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Parameters mirror the validated pipeline (scripts/nonlocal_phaseshift.py):
    gap solution (sigma, omega), complex fugacities y = (y1, y2, y3) from the
    Polyakov roots, parameter-state constants (Lambda, Gs, m0), temperature T,
    chemical potential mu, and form-factor modes a_S, a_V, a_D.
    """

    def __init__(self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
                 a_S=5, a_V=5, a_D=5, Gd=None,
                 include_diag=True, include_mixed=True,
                 device='mps', N_p=384, N_k=64,
                 p_max=10000.0, dz_deposit=1.0, z_deposit_max=13000.0):
        # z_deposit_max: |Omega| beyond ~13000 carries FD^2 ~ 1e-8 of the peak
        # weight; boxes fully outside the grid clamp to one bin and cancel
        # exactly, so a tighter domain halves the FFT/cumsum at no cost.
        self.device = device
        self.dtype = torch.float32 if device == 'mps' else torch.float64
        self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128

        self.sigma = sigma
        self.omega = omega
        # fugacities = Polyakov-loop eigenvalues x_a (mean = l, the quark
        # convention of MeanField_Potential.roots(l, lbar)). The occupation
        # formulas below give quark legs fugacity 1/y, so store y = 1/x_a.
        self.y = [1.0 / complex(v) for v in fugacities]
        self.Lambda = Lambda
        self.Gd = Gd if Gd is not None else Gs
        self.m0 = m0
        self.T = T
        self.mu = mu
        self.a_S, self.a_V, self.a_D = a_S, a_V, a_D
        self.include_diag = include_diag
        self.include_mixed = include_mixed


        # Radial grid: two Gauss-Legendre panels — the integrand decays like
        # p^-6 beyond the form-factor scale, so most nodes go below 3*Lambda.
        p_split = min(3.0 * Lambda, p_max)
        n_inner = (2 * N_p) // 3
        p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
        p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
        self.p_nodes = torch.cat([p1, p2])
        self.p_weights = torch.cat([w1, w2])

        # Angular grid on [-1, 1]
        self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)

        # Uniform z-deposit grid covering the full range of Omega
        self.dz = dz_deposit
        n_bins = int(2 * z_deposit_max / dz_deposit) + 1
        self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins,
                                        device=device, dtype=self.dtype)
        self.n_bins = n_bins
        # Pad the convolution FFT to a power of two: the natural size
        # 2*n_bins typically has large prime factors (Bluestein, ~10x slower).
        self.n_fft = fast_fft_len(2 * n_bins)

        self._kernel_pv_fft = None  # built lazily (depends only on the grid)
        # Kinematics are fugacity-pair independent: cache per P-grid so the
        # three pair evaluations at fixed (T, mu) share one computation.
        self._kin_cache_key = None
        self._kin_cache = None

    # ------------------------------------------------------------------
    # Kinematics and integrand weight (torch translation of
    # PolarizationKinematicsSym + inner_integrand_Im_Diquark4)
    # ------------------------------------------------------------------

    def _kinematics(self, P):
        """Non-local kinematics on the (P, p, k) grid.

        P : (N_P,) tensor. Returns dict of (N_P, N_p, N_k) tensors.
        """
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]

        arg_plus = p**2 + 0.25 * P**2 + p * P * k    # |p + P/2|^2
        arg_minus = p**2 + 0.25 * P**2 - p * P * k   # |p - P/2|^2
        q_plus = torch.sqrt(arg_plus)
        q_minus = torch.sqrt(arg_minus)

        # Non-local mass and effective chemical potential on each leg
        m_plus = self.m0 + self.sigma * form_factor(self.a_S, q_plus, self.Lambda)
        m_minus = self.m0 + self.sigma * form_factor(self.a_S, q_minus, self.Lambda)
        mu_plus = self.mu - self.omega * form_factor(self.a_V, q_plus, self.Lambda)
        mu_minus = self.mu - self.omega * form_factor(self.a_V, q_minus, self.Lambda)

        E_plus = torch.sqrt(arg_plus + m_plus**2)
        E_minus = torch.sqrt(arg_minus + m_minus**2)

        # Geometry factor and diquark form factor (depends on p only)
        term_geom = (p**2 - P**2 / 4 + m_plus * m_minus) / (E_plus * E_minus)
        FD = form_factor(self.a_D, p, self.Lambda)

        #phi-angle * Flavour / momentum  , pi from imaginary accounted in lorentz form
        #2pi * 2 / (2pi)^3 = 1/2pi^2

        #Nambu factor cancels out with Gd 

        # p^2/pi^2 prefactor and all quadrature weights fused in one place
        quad = (0.5 * (p**2 / np.pi**2) * FD**2
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])

        return {
            'E_plus': E_plus, 'E_minus': E_minus,
            'mu_plus': mu_plus, 'mu_minus': mu_minus,
            'term_geom': term_geom, 'quad': quad,
        }

    def _terms(self, kin, y1, y2):
        """The four (diag/mixed) terms: (weight W, energy Omega) pairs.

        Each term contributes  W(p,k) * Kern(z - Omega(p,k)); W is complex.
        Matches add_term(...) calls in inner_integrand_Im_Diquark4 with
        f2 = z - Omega.
        """
        T = self.T
        Ep, Em = kin['E_plus'], kin['E_minus']
        mup, mum = kin['mu_plus'], kin['mu_minus']
        geom = kin['term_geom']

        y1_t = torch.tensor(y1, device=self.device, dtype=self.complex_dtype)
        y2_t = torch.tensor(y2, device=self.device, dtype=self.complex_dtype)

        def occupations(x):
            """n(x, 1/y1) + n(x, 1/y2) — the n1-type sum in the C++ code."""
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return 1.0 / (ex / y1_t + 1.0) + 1.0 / (ex / y2_t + 1.0)

        def occupations_bar(x):
            """n(x, y2) + n(x, y1) — the n2-type sum."""
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return 1.0 / (ex * y2_t + 1.0) + 1.0 / (ex * y1_t + 1.0)

        phi1 = T * torch.angle(y1_t)
        phi2 = T * torch.angle(y2_t)
        phi_sum = phi1 + phi2

        terms = []
        if self.include_diag:
            # (--): f2 = z + mu+ + mu- - E+ + E-   ->  Omega = E+ - E- - mu+ - mu-
            W = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
            terms.append((W, Ep - Em - mup - mum + 1j*phi_sum))
            # (++): Omega = -E+ + E- - mu+ - mu-
            W = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
            terms.append((W, -Ep + Em - mup - mum + 1j*phi_sum))
        if self.include_mixed:
            # (-+): f2 = z + mu+ + mu- - E+ - E-   ->  Omega = E+ + E- - mu+ - mu-
            W = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
            terms.append((W, Ep + Em - mup - mum + 1j*phi_sum))
            # (+-): Omega = -(E+ + E-) - mu+ - mu-
            W = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
            terms.append((W, -Ep - Em - mup - mum + 1j*phi_sum))
        return terms

    # ------------------------------------------------------------------
    # Deposit + convolution
    # ------------------------------------------------------------------

    def _scatter_linear(self, target, positions, values):
        """Scatter `values` at continuous `positions` with linear binning."""
        pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor()
        frac = pos - idx
        idx = idx.long()
        N_P = target.shape[0]
        idx = idx.reshape(N_P, -1)
        frac = frac.reshape(N_P, -1)
        values = values.reshape(N_P, -1)
        target.scatter_add_(1, idx, values * (1 - frac))
        target.scatter_add_(1, idx + 1, values * frac)


    def _deposit(self, P_array, pair):
        """Deposit the real part of Omega while retaining the constant
        imaginary Polyakov shift for the PV kernel.

        Returns
        -------
        rho : complex tensor
            Spectral weight deposited versus Re(Omega).
        phi_sum : scalar tensor
            Imaginary Polyakov shift appearing in Omega.
        """
        P = torch.as_tensor(
            P_array,
            device=self.device,
            dtype=self.dtype
        )

        N_P = len(P)

        # exact grid key: (length, endpoints) alone could reuse kinematics
        # cached for a different grid with the same ends
        key = tuple(P.tolist())

        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key

        kin = self._kin_cache
        quad = kin['quad']

        y1 = self.y[int(pair[0]) - 1]
        y2 = self.y[int(pair[1]) - 1]

        y1_t = torch.tensor(
            y1, device=self.device, dtype=self.complex_dtype
        )
        y2_t = torch.tensor(
            y2, device=self.device, dtype=self.complex_dtype
        )

        phi1 = self.T * torch.angle(y1_t)
        phi2 = self.T * torch.angle(y2_t)
        phi_sum = phi1 + phi2

        step = torch.zeros(
            N_P,
            self.n_bins,
            device=self.device,
            dtype=self.complex_dtype
        )

        positions = []
        values = []

        for W, Omega in self._terms(kin, y1, y2):

            # Omega = Omega_R + i phi_sum
            #
            # Only Omega_R determines where the spectral weight is
            # deposited on the real z axis.  phi_sum is retained separately
            # and inserted into the complex PV kernel.
            Omega_R = Omega.real

            mid = 0.5 * (
                Omega_R[:, 1:, :] +
                Omega_R[:, :-1, :]
            )

            lo = torch.cat(
                [Omega_R[:, :1, :], mid],
                dim=1
            )

            hi = torch.cat(
                [mid, Omega_R[:, -1:, :]],
                dim=1
            )

            lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)

            hi = torch.maximum(
                hi,
                lo + 0.01 * self.dz
            )

            height = (quad * W) / (hi - lo)

            positions += [lo, hi]
            values += [height, -height]

        pos = torch.cat(
            [p.reshape(N_P, -1) for p in positions],
            dim=1
        )

        values = torch.cat(
            [v.reshape(N_P, -1) for v in values],
            dim=1
        )

        self._scatter_linear(step, pos, values)

        rho = torch.cumsum(step, dim=1) * self.dz

        return rho, phi_sum


    def _kernel_fft_pv(self, phi_sum):
        """FFT of the bin-averaged retarded kernel

            K(x) = -1 / (x - i*phi_sum + i*eps)

        corresponding to

            1 / (z - Omega + i eps)

        with

            Omega = Omega_R + i*phi_sum.
        """
        n_fft = self.n_fft

        j = torch.arange(
            n_fft,
            device=self.device,
            dtype=self.dtype
        )

        f = torch.where(
            j < n_fft // 2,
            j,
            j - n_fft
        ) * self.dz

        half = self.dz / 2

        eps = 1e-8

        # Omega = Omega_R + i phi_sum
        #
        # z - Omega + i eps
        # = z - Omega_R - i phi_sum + i eps
        #
        z1 = (
            f - half - 1j * phi_sum
        ).to(self.complex_dtype) + 1j * eps

        z2 = (
            f + half - 1j * phi_sum
        ).to(self.complex_dtype) + 1j * eps

        # Bin average of 1/(x - i phi_sum + i eps)
        kernel = (
            torch.log(z2) - torch.log(z1)
        ) / self.dz

        # Keep the same overall sign convention as your previous kernel.
        kernel = -kernel

        return torch.fft.fft(kernel)

    
    # def _deposit(self, P_array, pair):
    #     """Deposit quadrature-weighted Re(W), Im(W) as a density on the z grid.

    #     Each (p, k) node carries integrated weight quad*W concentrated at
    #     z' = Omega(p, k). Point (spike) deposition would leave gaps between
    #     nodes that the narrow Lorentzian kernel falls into, so instead each
    #     node's mass is spread as a BOX over its local Omega-cell — the
    #     interval between the midpoints to its p-neighbours (at fixed k).
    #     Boxes are accumulated as +/- step functions and turned into a
    #     density with a cumulative sum: exact piecewise-constant density
    #     for any bin size, with resolution automatically matching the
    #     quadrature resolution.

    #     Returns rho_re, rho_im of shape (N_P, n_bins) — mass per bin.
    #     """
    #     P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
    #     N_P = len(P)
    #     key = (N_P, float(P[0]), float(P[-1]))
    #     if self._kin_cache_key != key or self._kin_cache is None:
    #         self._kin_cache = self._kinematics(P)
    #         self._kin_cache_key = key
    #     kin = self._kin_cache
    #     quad = kin['quad']  # (1, N_p, N_k), broadcasts against W

    #     y1 = self.y[int(pair[0]) - 1]
    #     y2 = self.y[int(pair[1]) - 1]

    #     step = torch.zeros(
    #         N_P,
    #         self.n_bins,
    #         device=self.device,
    #         dtype=self.complex_dtype
    #     )

    #     positions = []
    #     values = []

    #     for W, Omega in self._terms(kin, y1, y2):
    #         # Omega is complex:
    #         # Omega = Omega_R + i Omega_I
    #         #
    #         # Omega_I is constant, so deposit along Omega_R.
    #         Omega_R = Omega.real

    #         mid = 0.5 * (
    #             Omega_R[:, 1:, :] + Omega_R[:, :-1, :]
    #         )

    #         lo = torch.cat(
    #             [Omega_R[:, :1, :], mid], dim=1
    #         )
    #         hi = torch.cat(
    #             [mid, Omega_R[:, -1:, :]], dim=1
    #         )

    #         lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)

    #         hi = torch.maximum(
    #             hi,
    #             lo + 0.01 * self.dz
    #         )

    #         # W remains fully complex
    #         height = (quad * W) / (hi - lo)

    #         positions += [lo, hi]
    #         values += [height, -height]

    #     pos = torch.cat(
    #         [p.reshape(N_P, -1) for p in positions],
    #         dim=1
    #     )

    #     values = torch.cat(
    #         [v.reshape(N_P, -1) for v in values],
    #         dim=1
    #     )

    #     self._scatter_linear(step, pos, values)

    #     rho = torch.cumsum(step, dim=1) * self.dz

    #     return rho



    # def _kernel_fft_pv(self):
    #     if self._kernel_pv_fft is not None:
    #         return self._kernel_pv_fft

    #     n_fft = self.n_fft

    #     j = torch.arange(
    #         n_fft,
    #         device=self.device,
    #         dtype=self.dtype
    #     )

    #     # Real z - Omega differences on the periodic FFT grid
    #     f = torch.where(
    #         j < n_fft // 2,
    #         j,
    #         j - n_fft
    #     ) * self.dz

    #     # Retarded prescription:
    #     #
    #     #       1
    #     #   -----------
    #     #   z - Omega + i eps
    #     #
    #     # with eps -> 0^+
    #     eps = 10

    #     f = f.to(self.complex_dtype) + 1j * eps

    #     # Direct kernel
    #     k_pv = -1.0 / f

    #     self._kernel_pv_fft = torch.fft.fft(k_pv)

    #     return self._kernel_pv_fft


    # def _kernel_fft_pv(self):
    #     if self._kernel_pv_fft is not None:
    #         return self._kernel_pv_fft

    #     n_fft = self.n_fft

    #     j = torch.arange(
    #         n_fft,
    #         device=self.device,
    #         dtype=self.dtype,
    #     )

    #     # Signed z - Omega coordinate on the periodic FFT grid
    #     f = torch.where(
    #         j < n_fft // 2,
    #         j,
    #         j - n_fft,
    #     ) * self.dz

    #     half = self.dz / 2

    #     # Retarded prescription:
    #     #
    #     #       1
    #     # ----------------
    #     # z - Omega + i eps
    #     #
    #     eps = 1e-1

    #     z1 = (
    #         f - half
    #     ).to(self.complex_dtype) + 1j * eps

    #     z2 = (
    #         f + half
    #     ).to(self.complex_dtype) + 1j * eps

    #     # Exact bin average of 1/(x + i eps)
    #     kernel = (
    #         torch.log(z2) - torch.log(z1)
    #     ) / self.dz

    #     self._kernel_pv_fft = torch.fft.fft(-kernel)

    #     return self._kernel_pv_fft

    # def pi_deposit_grid(self, P_array, pair="12"):

    #     rho = self._deposit(P_array, pair)   # complex rho

    #     fft_pv = self._kernel_fft_pv()

    #     rho_f = torch.fft.fft(
    #         rho,
    #         n=self.n_fft,
    #         dim=1
    #     )

    #     Pi = torch.fft.ifft(
    #         rho_f * fft_pv,
    #         n=self.n_fft,
    #         dim=1
    #     )[:, :self.n_bins]

    #     return self.z_deposit, Pi



    def pi_deposit_grid(self, P_array, pair="12"):

        rho, phi_sum = self._deposit(P_array, pair)

        fft_pv = self._kernel_fft_pv(phi_sum)

        rho_f = torch.fft.fft(
            rho,
            n=self.n_fft,
            dim=1
        )

        Pi = torch.fft.ifft(
            rho_f * fft_pv,
            n=self.n_fft,
            dim=1
        )[:, :self.n_bins]

        return self.z_deposit, Pi

    def im_pi(self, z_grid, P_array, pair="12"):
        """Imaginary part of Pi(z,P) at requested z points."""

        z_dep, Pi_dep = self.pi_deposit_grid(P_array, pair)

        z = torch.as_tensor(
            z_grid,
            device=self.device,
            dtype=self.dtype
        )

        pos = ((z - z_dep[0]) / self.dz).clamp(
            0, self.n_bins - 2
        )

        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]

        Pi = (
            Pi_dep[:, idx] * (1 - frac)
            + Pi_dep[:, idx + 1] * frac
        )

        return Pi.imag


    def re_pi(self, z_grid, P_array, pair="12"):
        """Real part of Pi(z,P) at requested z points."""

        z_dep, Pi_dep = self.pi_deposit_grid(P_array, pair)

        z = torch.as_tensor(
            z_grid,
            device=self.device,
            dtype=self.dtype
        )

        pos = ((z - z_dep[0]) / self.dz).clamp(
            0, self.n_bins - 2
        )

        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]

        Pi = (
            Pi_dep[:, idx] * (1 - frac)
            + Pi_dep[:, idx + 1] * frac
        )

        return Pi.real

    def phase_shift_deposit_grid(self, P_array, pair="12", z_window=None):
        z_dep, Pi = self.pi_deposit_grid(P_array, pair)

        if z_window is not None:
            mask = z_dep.abs() <= z_window
            Pi = torch.where(
                mask[None, :],
                Pi,
                torch.zeros_like(Pi)
            )

        re = Pi.real
        im = Pi.imag

        delta = -torch.atan2(
            -im,
            1.0 / (2.0 * self.Gd) - re
        )

        return z_dep, delta



















import torch
import numpy as np

class TorchDiquarkDiscontinuityCalculator:
    """
    Non-local diquark polarization functions Pi_1 and Pi_2 and
    the diquark discontinuity: DiscDiquark(z,P) = (1/i) log[D_+(z,P) / D_-(z,P)]
    """

    def __init__(
        self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
        a_S, a_V, a_D, Gd=None, include_diag=False, include_mixed=True,
        device='mps', N_p=384, N_k=64, p_max=None, dz_deposit=1.0,
        z_deposit_max=13000.0, chunk_size=64, scheme=2, **kwargs
    ):
        self.scheme = _check_scheme(scheme)
        self.device = device
        self.dtype = torch.float32 if device == 'mps' else torch.float64
        self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128

        self.sigma = sigma
        self.omega = omega
        # fugacities = Polyakov-loop eigenvalues x_a (mean = l, the quark
        # convention of MeanField_Potential.roots(l, lbar)). The occupation
        # formulas below give quark legs fugacity 1/y, so store y = 1/x_a.
        self.y = [1.0 / complex(v) for v in fugacities]
        self.Lambda = Lambda
        self.Gd = Gd if Gd is not None else Gs
        self.m0 = m0
        self.T = T
        self.mu = mu

        self.a_S = a_S
        self.a_V = a_V
        self.a_D = a_D

        self.include_diag = include_diag
        self.include_mixed = include_mixed
        # cap the P-chunk so per-chunk memory stays ~ production size
        # (64 q x 584 x 90 nodes): finer grids no longer run out of GPU memory
        if chunk_size is not None:
            chunk_size = max(4, min(int(chunk_size), int(64 * 584 * 90 / (N_p * N_k))))
        self.chunk_size = chunk_size

        if p_max is None:
            p_max = Lambda if self.a_S == 0 else 10000.0

        p_split = min(3.0 * Lambda, p_max)
        n_inner = (2 * N_p) // 3

        if p_split >= p_max:
            self.p_nodes, self.p_weights = gauss_legendre(0.0, p_max, N_p, device, self.dtype)
        else:
            p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
            p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
            self.p_nodes = torch.cat([p1, p2])
            self.p_weights = torch.cat([w1, w2])

        self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)

        self.dz = dz_deposit
        n_bins = int(2 * z_deposit_max / dz_deposit) + 1
        self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins, device=device, dtype=self.dtype)
        self.n_bins = n_bins
        self.n_fft = fast_fft_len(2 * n_bins)

        self._kernels_fft = None
        self._kin_cache_key = None
        self._kin_cache = None

    def _ff_weight_sym(self, a, p, P, k):
        """Vertex weight in the symmetric frame (see _ff_sym)."""
        return _ff_sym(self.scheme, a, p, P, k, self.Lambda)

    def _scalars(self, y1, y2):
        y1, y2 = complex(y1), complex(y2)
        return torch.tensor([self.m0, self.sigma, self.mu, self.omega, self.Lambda,
                             self.T, y1.real, y1.imag, y2.real, y2.imag,
                             float(self.z_deposit[0]), self.dz],
                            device=self.device, dtype=self.dtype)

    def _clip(self):
        # e^{+-60} squared overflows float32; e^{-40} is far below its eps.
        return 60.0 if self.dtype == torch.float64 else 40.0


    def _kinematics(self, P):
        return _disc_kinematics(P, self.p_nodes, self.k_nodes, self.p_weights,
                                self.k_weights, self._scalars(0, 0), int(self.a_S),
                                int(self.a_V), int(self.a_D), self.scheme)


    def _terms_reim(self, kin, y1, y2):
        """The diag/mixed terms as (Re W, Im W, Omega); see _disc_terms."""
        s_ = self._scalars(y1, y2)
        return _disc_terms(kin, s_[5], ((s_[6], s_[7]), (s_[8], s_[9])),
                           self._clip(), self.include_diag, self.include_mixed)


    def _terms(self, kin, y1, y2):
        """Complex-W view of _terms_reim (kept for external callers)."""
        return [(torch.complex(w_re, w_im), Omega)
                for w_re, w_im, Omega in self._terms_reim(kin, y1, y2)]

    def _scatter_linear(self, target, positions, values):
        pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx, frac = pos.floor(), pos - pos.floor()
        idx = idx.long()
        N_P = target.shape[0]

        idx, frac, values = idx.reshape(N_P, -1), frac.reshape(N_P, -1), values.reshape(N_P, -1)
        target.scatter_add_(1, idx, values * (1 - frac))
        target.scatter_add_(1, idx + 1, values * frac)

    def _deposit(self, P_array, pair):
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P = len(P)
        s_ = self._scalars(self.y[int(pair[0]) - 1], self.y[int(pair[1]) - 1])
        static = (self._clip(), bool(self.include_diag), bool(self.include_mixed),
                  self.n_bins)
        if _compile_active(self.device):
            idx, frac, val_re, val_im = _call_fused(
                _disc_cells, P, self.p_nodes, self.k_nodes, self.p_weights,
                self.k_weights, s_, int(self.a_S), int(self.a_V), int(self.a_D),
                self.scheme, *static)
        else:
            # eager: kinematics are pair-independent -> cache per P-grid
            key = tuple(P.tolist())
            if self._kin_cache_key != key or self._kin_cache is None:
                self._kin_cache = self._kinematics(P)
                self._kin_cache_key = key
            idx, frac, val_re, val_im = _disc_cells_from_kin(self._kin_cache, s_, *static)

        # Re and Im share deposit positions: one (2, N_P, n_bins) buffer
        step = torch.zeros(2, N_P, self.n_bins, device=self.device, dtype=self.dtype)
        _scatter_steps(step[0], idx, frac, val_re)
        _scatter_steps(step[1], idx, frac, val_im)
        del idx, frac, val_re, val_im
        rho = torch.cumsum(step, dim=2) * self.dz
        return rho[0], rho[1]


    def _kernel_ffts(self):
        if self._kernels_fft is not None:
            return self._kernels_fft
        n_fft = self.n_fft
        j = torch.arange(n_fft, device=self.device, dtype=self.dtype)
        f = torch.where(j < n_fft // 2, j, j - n_fft) * self.dz
        half = self.dz / 2

        k_lorentz = (torch.atan((f + half) / GAMMA_LORENTZ) - torch.atan((f - half) / GAMMA_LORENTZ)) / self.dz
        k_pv = 0.5 * (torch.log((f + half)**2 + G_PRINCIPAL**2) - torch.log((f - half)**2 + G_PRINCIPAL**2)) / self.dz

        self._kernels_fft = (torch.fft.rfft(k_lorentz), torch.fft.rfft(k_pv))
        return self._kernels_fft

    def im_pi12_deposit_grid(self, P_array, pair="12"):
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P, chunk_size = len(P), self.chunk_size if self.chunk_size is not None else len(P)
        fft_lorentz, fft_pv = self._kernel_ffts()
        n_fft = self.n_fft

        im_pi_1 = torch.empty(N_P, self.n_bins, device=self.device, dtype=self.dtype)
        im_pi_2 = torch.empty(N_P, self.n_bins, device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            for i in range(0, N_P, chunk_size):
                P_chunk = P[i:i + chunk_size]
                rho_re, rho_im = self._deposit(P_chunk, pair)
                rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
                rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)

                im1_f = rho_re_f * fft_lorentz - rho_im_f * fft_pv
                im2_f = -rho_re_f * fft_lorentz - rho_im_f * fft_pv

                im1_chunk = torch.fft.irfft(im1_f, n=n_fft, dim=1)[:, :self.n_bins]
                im2_chunk = torch.fft.irfft(im2_f, n=n_fft, dim=1)[:, :self.n_bins]

                n_chunk = len(P_chunk)
                im_pi_1[i:i + n_chunk] = im1_chunk
                im_pi_2[i:i + n_chunk] = im2_chunk
                del rho_re, rho_im, rho_re_f, rho_im_f, im1_f, im2_f, im1_chunk, im2_chunk

        return self.z_deposit, im_pi_1, im_pi_2

    def im_pi12(self, z_grid, P_array, pair="12"):
        z_dep, im1_dep, im2_dep = self.im_pi12_deposit_grid(P_array, pair)
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        pos = ((z - z_dep[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]
        im1 = im1_dep[:, idx] * (1 - frac) + im1_dep[:, idx + 1] * frac
        im2 = im2_dep[:, idx] * (1 - frac) + im2_dep[:, idx + 1] * frac
        return im1, im2

    def re_pi_kk(self, z_grid, im_pi, z_chunk_size=2048):
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        N_z = len(z)
        eps = 1e-9 if self.dtype == torch.float64 else 1e-2
        
        dz_seg = z[1:] - z[:-1]
        slope = (im_pi[:, 1:] - im_pi[:, :-1]) / dz_seg
        offset = im_pi[:, :-1]
        
        base = (slope * dz_seg).sum(dim=1, keepdim=True)
        re_kk_chunks = []
        
        with torch.inference_mode():
            for i in range(0, N_z, z_chunk_size):
                z_sub = z[i:i + z_chunk_size]
                
                on_knot = torch.isclose(z_sub[:, None], z[None, :], atol=eps).any(dim=1)
                z_safe = torch.where(on_knot, z_sub + eps, z_sub)
                
                d_right = z[None, 1:] - z_safe[:, None]
                d_left = z[None, :-1] - z_safe[:, None]
                log_ratio = torch.log(torch.abs(d_right / d_left))
                
                const_term = offset - slope * z[None, :-1]
                const_part = const_term @ log_ratio.T
                term_matrix = slope @ log_ratio.T
                
                # Correct broadcasting shape [1, z_chunk_size]
                lin_part = term_matrix * z_safe[None, :]
                
                re_kk_sub = (base + const_part + lin_part) / np.pi
                re_kk_chunks.append(re_kk_sub)
                
                del on_knot, z_safe, d_right, d_left, log_ratio, const_term, const_part, term_matrix, lin_part
                
        # Concatenate along the z-grid dimension (dim=1)
        return torch.cat(re_kk_chunks, dim=1)
        
    def _pi12_parts(self, P_chunk, pair="12"):
        """(Re Pi_1, Im Pi_1, Re Pi_2, Im Pi_2) on the deposit grid for one
        P-chunk, as one complex convolution of the deposited weight:
            Pi_1 = -(K_PV - i K_L) * rho,   Pi_2 = -(K_PV + i K_L) * rho.
        (See disc_diquark_deposit_grid for why not Kramers-Kronig.)"""
        fft_l, fft_pv = self._kernel_ffts()
        n_fft, n_bins = self.n_fft, self.n_bins

        def irf(spec):
            return torch.fft.irfft(spec, n=n_fft, dim=1)[:, :n_bins]

        rho_re, rho_im = self._deposit(P_chunk, pair)
        A = torch.fft.rfft(rho_re, n=n_fft, dim=1)
        B = torch.fft.rfft(rho_im, n=n_fft, dim=1)
        del rho_re, rho_im
        X, Y = irf(A * fft_pv), irf(B * fft_l)
        U, V = irf(A * fft_l), irf(B * fft_pv)
        del A, B
        # Im parts identical to the legacy im_pi12_deposit_grid
        return -X - Y, U - V, -X + Y, -U - V

    def pi12(self, z_grid, P_array, pair="12"):
        """Pi_1, Pi_2 (complex, (N_P, N_z)) at arbitrary z points.

        Built on the deposit grid by the direct complex convolution and
        linearly interpolated to z_grid. (The former version reconstructed
        Re Pi with a piecewise Kramers-Kronig sum over the finite grid: O(N_z^2)
        and truncation-biased for complex fugacities.)"""
        z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
        pos = ((z - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
        idx = pos.floor().long()
        frac = (pos - idx.to(self.dtype))[None, :]

        def interp(f):
            return f[:, idx] * (1 - frac) + f[:, idx + 1] * frac

        P = torch.as_tensor(P_array,  # numpy, list or (CUDA) tensor
                             device=self.device, dtype=self.dtype)
        chunk_size = self.chunk_size if self.chunk_size is not None else len(P)
        Pi1_chunks, Pi2_chunks = [], []
        with torch.inference_mode():
            for i in range(0, len(P), chunk_size):
                re1, im1, re2, im2 = self._pi12_parts(P[i:i + chunk_size], pair)
                Pi1_chunks.append(torch.complex(interp(re1), interp(im1)))
                Pi2_chunks.append(torch.complex(interp(re2), interp(im2)))
                del re1, im1, re2, im2
        return torch.cat(Pi1_chunks, dim=0), torch.cat(Pi2_chunks, dim=0)

    def pi12_kk(self, z_grid, P_array, pair="12"):
        """Legacy pi12 (piecewise Kramers-Kronig over the finite grid)."""
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        N_P, chunk_size = len(P), self.chunk_size if self.chunk_size is not None else len(P)
        Pi1_chunks, Pi2_chunks = [], []

        # Full constructed/deposited z range
        z_kk = self.z_deposit

        with torch.inference_mode():
            for i in range(0, N_P, chunk_size):
                P_chunk = P[i:i + chunk_size]

                # Get Im Pi on the full deposit grid
                im1, im2 = self.im_pi12(z_kk, P_chunk, pair)

                # KK transform over the full [-z_deposit_max, z_deposit_max] range
                re1_full = self.re_pi_kk(z_kk, im1)
                re2_full = -self.re_pi_kk(z_kk, im2)

                # Interpolate Re Pi from the full KK grid onto requested z_grid
                z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)

                pos = ((z - z_kk[0]) / self.dz).clamp(0, self.n_bins - 2)
                idx = pos.floor().long()
                frac = pos - idx.to(self.dtype)

                re1 = re1_full[:, idx] * (1 - frac) + re1_full[:, idx + 1] * frac
                re2 = re2_full[:, idx] * (1 - frac) + re2_full[:, idx + 1] * frac

                # Imaginary parts are also evaluated on requested z_grid
                im1_out, im2_out = self.im_pi12(z, P_chunk, pair)

                Pi1_chunks.append(torch.complex(re1, im1_out))
                Pi2_chunks.append(torch.complex(re2, im2_out))

        return torch.cat(Pi1_chunks, dim=0), torch.cat(Pi2_chunks, dim=0)




    def diquark_propagators(self, z_grid, P_array, pair="12"):
        Pi1, Pi2 = self.pi12(z_grid, P_array, pair)
        inv_2Gd = 1.0 / (4.0 * self.Gd)
        return inv_2Gd - Pi1, inv_2Gd - Pi2

    def disc_diquark(self, z_grid, P_array, pair="12"):
        P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
        chunk_size = self.chunk_size if self.chunk_size is not None else len(P)
        disc_chunks, inv_2Gd = [], 1.0 / (4.0 * self.Gd)

        with torch.inference_mode():
            for i in range(0, len(P), chunk_size):
                P_chunk = P[i:i + chunk_size]
                Pi1, Pi2 = self.pi12(z_grid, P_chunk, pair)
                D_plus, D_minus = inv_2Gd - Pi1, inv_2Gd - Pi2
                disc_re = torch.angle(D_plus) - torch.angle(D_minus)
                disc_im = -torch.log(torch.abs(D_plus) / torch.abs(D_minus))
                disc_chunks.append(-torch.complex(disc_re, disc_im))
                del Pi1, Pi2, D_plus, D_minus

        return 0.5*torch.cat(disc_chunks, dim=0)

    def disc_diquark_deposit_grid(self, P_array, pair="12", z_window=None,
                                  method="direct"):
        """
        Diquark discontinuity on the full deposited energy grid.

        method="direct" (default): both polarisation functions as ONE complex
        convolution of the deposited spectral weight rho = rho_re + i rho_im,
            Pi_1 = -(K_PV - i K_L) * rho,     Pi_2 = -(K_PV + i K_L) * rho,
        i.e. Re and Im together, with no second transform.

        method="kk" (legacy, disc_diquark_deposit_grid_kk): Im Pi from the
        convolution, then Re Pi by a second Kramers-Kronig transform over the
        finite grid. With complex Polyakov fugacities Im Pi contains PV(rho_im),
        whose 1/z tail the finite grid truncates, so Re Pi (and the pressure)
        converge only like 1/z_deposit_max: at the default 13000 MeV the
        diquark pressure was low by tens of percent. On an infinite grid both
        methods agree (H^2 = -1); "direct" is exact on a grid that merely
        covers the support of rho, and needs 6 FFTs instead of 8.
        z_window is only supported by the legacy method.

        Returns:
            z_dep: (N_z,)
            disc:  (N_P, N_z)
        """
        if method == "kk" or z_window is not None:
            return self.disc_diquark_deposit_grid_kk(P_array, pair, z_window)
        if method != "direct":
            raise ValueError(f"unknown method {method!r}")

        z_dep = self.z_deposit
        chunk_size = len(P_array) if self.chunk_size is None else self.chunk_size
        inv_2Gd = 1.0 / (4.0 * self.Gd)
        P_all = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)

        disc_chunks = []
        with torch.inference_mode():
            for i in range(0, len(P_all), chunk_size):
                re1, im1, re2, im2 = self._pi12_parts(P_all[i:i + chunk_size], pair)

                D_plus = torch.complex(inv_2Gd - re1, -im1)
                D_minus = torch.complex(inv_2Gd - re2, -im2)
                disc_re = torch.angle(D_plus) - torch.angle(D_minus)
                disc_im = -torch.log(torch.abs(D_plus) / torch.abs(D_minus))
                disc_chunks.append(-0.5 * torch.complex(disc_re, disc_im))
                del D_plus, D_minus, disc_re, disc_im, re1, im1, re2, im2

        return z_dep, torch.cat(disc_chunks, dim=0)

    def disc_diquark_deposit_grid_kk(self, P_array, pair="12", z_window=None):
        """Legacy double-transform version (see disc_diquark_deposit_grid).

        Kept for comparison; converges only like 1/z_deposit_max for complex
        fugacities.

        Returns:
            z_dep: (N_z,)
            disc:  (N_P, N_z)
        """
        z_dep = self.z_deposit

        if self.chunk_size is None:
            chunk_size = len(P_array)
        else:
            chunk_size = self.chunk_size

        disc_chunks = []
        inv_2Gd = 1.0 / (4.0 * self.Gd)

        with torch.inference_mode():
            for i in range(0, len(P_array), chunk_size):
                P_chunk = P_array[i:i + chunk_size]

                # Calculate Im Pi1 and Im Pi2 on the deposit grid
                _, im1, im2 = self.im_pi12_deposit_grid(
                    P_chunk, pair
                )

                # Optional energy window
                if z_window is not None:
                    mask = z_dep.abs() <= z_window
                    im1 = torch.where(mask[None, :], im1, 0.0)
                    im2 = torch.where(mask[None, :], im2, 0.0)

                # FFT-based Kramers-Kronig reconstruction
                im1_f = torch.fft.rfft(im1, n=self.n_fft, dim=1)
                im2_f = torch.fft.rfft(im2, n=self.n_fft, dim=1)

                _, fft_pv = self._kernel_ffts()

                re1 = -torch.fft.irfft(
                    im1_f * fft_pv,
                    n=self.n_fft,
                    dim=1
                )[:, :self.n_bins] * self.dz / np.pi

                re2 = torch.fft.irfft(
                    im2_f * fft_pv,
                    n=self.n_fft,
                    dim=1
                )[:, :self.n_bins] * self.dz / np.pi

                # Construct propagators
                D_plus = torch.complex(inv_2Gd - re1, -im1)
                D_minus = torch.complex(inv_2Gd - re2, -im2)

                # Discontinuity
                disc_re = torch.angle(D_plus) - torch.angle(D_minus)
                disc_im = -torch.log(
                    torch.abs(D_plus) / torch.abs(D_minus)
                )

                disc = -0.5 * torch.complex(disc_re, disc_im)

                disc_chunks.append(disc)

        return z_dep, torch.cat(disc_chunks, dim=0)






def solve_point(*args, **kwargs):
    """Gap solution + calculator inputs; forwards to torch_thermo_diquark.solve_point
    (kept so `from TorchDeltaCalculator import solve_point` keeps working)."""
    from torch_thermo_diquark import solve_point as _solve_point
    return _solve_point(*args, **kwargs)
