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

The 0.01-MeV Lorentzian the GSL code resolves by adaptive subdivision is
handled exactly by using the analytic antiderivative of each kernel over a
deposit bin (bin-averaged kernel), so a ~1 MeV deposit grid suffices.

Everything runs on 'mps', 'cuda', or 'cpu'; float32/complex64 on MPS,
float64/complex128 otherwise (TorchJCalculator convention).
"""

import numpy as np
import torch
from scipy.special import roots_legendre


# Kernel regulators — fixed in the C++ integrand (NonLocal_Diquark.cpp)
GAMMA_LORENTZ = 1e-2   # width of K(f2, gamma) Lorentzian [MeV]
G_PRINCIPAL = 1e-7     # regulator of the principal-value kernel f2/(f2^2+G^2)


def form_factor(a, x, Lambda):
    """Non-local form factor, mode selected by `a` (C++ Form2Factor)."""
    if a == 0:
        return torch.ones_like(x)
    if a == 1:
        return (x <= Lambda).to(x.dtype)
    exponent = {2: 20, 3: 10, 4: 6, 5: 4, 6: None}[int(a)]
    if exponent is None:  # a == 6: Gaussian
        return torch.exp(-np.log(2.0) * x * x / (Lambda * Lambda))
    return 1.0 / (1.0 + (x / Lambda) ** exponent)


def n_complex(x_over_T, y):
    """Fermi occupation with complex fugacity: 1 / (exp(x/T) * y + 1).

    x_over_T is clamped so exp() never overflows float32; for x/T > 60 the
    occupation is < 1e-26 and the clamp is invisible physically.
    """
    ex = torch.exp(torch.clamp(x_over_T, min=-60.0, max=60.0))
    return 1.0 / (ex.to(y.dtype) * y + 1.0)


def gauss_legendre(a, b, n, device, dtype):
    """Gauss-Legendre nodes/weights on [a, b] as torch tensors."""
    x, w = roots_legendre(n)
    nodes = torch.tensor((b - a) / 2 * (x + 1) + a, device=device, dtype=dtype)
    weights = torch.tensor((b - a) / 2 * w, device=device, dtype=dtype)
    return nodes, weights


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


class TorchDeltaCalculator:
    """Non-local diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Parameters mirror the validated pipeline (scripts/nonlocal_phaseshift.py):
    gap solution (sigma, omega), complex fugacities y = (y1, y2, y3) from the
    Polyakov roots, parameter-state constants (Lambda, Gs, m0), temperature T,
    chemical potential mu, and form-factor modes a_S, a_V, a_D.
    """

    def __init__(self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
                 a_S=5, a_V=5, a_D=5, Gd=None,
                 include_diag=False, include_mixed=True,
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
        self.y = [complex(v) for v in fugacities]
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
        self.n_fft = 1 << (2 * n_bins - 1).bit_length()

        self._kernels_fft = None  # built lazily (depends only on the grid)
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

        terms = []
        if self.include_diag:
            # (--): f2 = z + mu+ + mu- - E+ + E-   ->  Omega = E+ - E- - mu+ - mu-
            W = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
            terms.append((W, Ep - Em - mup - mum))
            # (++): Omega = -E+ + E- - mu+ - mu-
            W = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
            terms.append((W, -Ep + Em - mup - mum))
        if self.include_mixed:
            # (-+): f2 = z + mu+ + mu- - E+ - E-   ->  Omega = E+ + E- - mu+ - mu-
            W = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
            terms.append((W, Ep + Em - mup - mum))
            # (+-): Omega = -(E+ + E-) - mu+ - mu-
            W = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
            terms.append((W, -Ep - Em - mup - mum))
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
        key = (N_P, float(P[0]), float(P[-1]))
        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key
        kin = self._kin_cache
        quad = kin['quad']  # (1, N_p, N_k), broadcasts against W

        y1 = self.y[int(pair[0]) - 1]
        y2 = self.y[int(pair[1]) - 1]

        step_re = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
        step_im = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)

        # Collect box edges (+height at lo, -height at hi) from all terms,
        # then scatter once — fewer GPU kernel launches than per-term scatters.
        positions, values_re, values_im = [], [], []
        for W, Omega in self._terms(kin, y1, y2):
            # Omega-cell of each p-node: midpoints to neighbours along p
            mid = 0.5 * (Omega[:, 1:, :] + Omega[:, :-1, :])
            lo = torch.cat([Omega[:, :1, :], mid], dim=1)
            hi = torch.cat([mid, Omega[:, -1:, :]], dim=1)
            lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
            # guard zero-width cells only; the step+cumsum deposition handles
            # boxes narrower than a bin exactly (no need to widen them)
            hi = torch.maximum(hi, lo + 0.01 * self.dz)

            height_re = (quad * W.real) / (hi - lo)
            height_im = (quad * W.imag) / (hi - lo)

            positions += [lo, hi]
            values_re += [height_re, -height_re]
            values_im += [height_im, -height_im]

        pos = torch.cat([p.reshape(N_P, -1) for p in positions], dim=1)
        self._scatter_linear(step_re, pos,
                             torch.cat([v.reshape(N_P, -1) for v in values_re], dim=1))
        self._scatter_linear(step_im, pos,
                             torch.cat([v.reshape(N_P, -1) for v in values_im], dim=1))

        # cumulative sum of steps -> density; x bin width -> mass per bin
        rho_re = torch.cumsum(step_re, dim=1) * self.dz
        rho_im = torch.cumsum(step_im, dim=1) * self.dz
        return rho_re, rho_im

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
        k_pv = 0.5 * (torch.log((f + half)**2 + G_PRINCIPAL**2)
                      - torch.log((f - half)**2 + G_PRINCIPAL**2)) / self.dz

        self._kernels_fft = (torch.fft.rfft(k_lorentz), torch.fft.rfft(k_pv))
        return self._kernels_fft

    def im_pi_deposit_grid(self, P_array, pair="12"):
        """ImPi on the full deposit grid: returns (z_deposit, ImPi (N_P, n_bins))."""
        rho_re, rho_im = self._deposit(P_array, pair)
        fft_lorentz, fft_pv = self._kernel_ffts()

        n_fft = self.n_fft
        rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
        rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)

        conv = torch.fft.irfft(rho_re_f * fft_lorentz + rho_im_f * fft_pv,
                               n=n_fft, dim=1)[:, :self.n_bins]
        # I(z_n) = sum_m rho_bin[m] * mean_bin(K)(z_n - z_m): rho_bin is mass
        # per bin and the bin-averaged kernels carry the 1/dz, so `conv` IS
        # the integral — no extra bin-width factor.
        return self.z_deposit, conv

    def im_pi(self, z_grid, P_array, pair="12"):
        """ImPi(z, P): (N_P, N_z) tensor at the requested z points."""
        z_dep, im_dep = self.im_pi_deposit_grid(P_array, pair)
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

    def phase_shift(self, z_grid, P_array, pair="12"):
        """delta(z, P) = -atan2(-ImPi, 1/(2 Gd) - RePi_KK): (N_P, N_z) tensor."""
        im = self.im_pi(z_grid, P_array, pair)
        re = self.re_pi_kk(z_grid, im)
        return -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re)

    def phase_shift_deposit_grid(self, P_array, pair="12", z_window=None):
        """delta(z, P) on the full 1-MeV deposit grid, KK via FFT.

        The Kramers-Kronig transform IS a principal-value convolution,
            RePi(z) = (1/pi) PV int dz' ImPi(z') / (z' - z)
                    = -(1/pi) (ImPi * K_PV)(z),
        so on the uniform deposit grid it reuses the same bin-averaged PV
        kernel as the ImPi construction — no sparse-grid segment sum, no
        interpolation loss. This is both more accurate and cheaper than
        re_pi_kk on a coarse output grid.

        z_window : optionally zero ImPi outside |z| <= z_window before the
        transform, to mimic the reference pipeline's finite KK range.

        Returns (z_deposit, delta) with delta of shape (N_P, n_bins).
        """
        z_dep, im = self.im_pi_deposit_grid(P_array, pair)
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
