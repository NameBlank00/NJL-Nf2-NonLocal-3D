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



import numpy as np
import torch
from scipy.special import roots_legendre
from TorchDeltaCalculator import TorchPionCalculator

# Kernel regulators — fixed in the C++ integrand (NonLocal_Diquark.cpp)
GAMMA_LORENTZ = 1e-5   # width of K(f2, gamma) Lorentzian [MeV]
G_PRINCIPAL = 1e-10     # regulator of the principal-value kernel f2/(f2^2+G^2)


def form_factor(a, x, Lambda):
    """Non-local form factor, mode selected by `a` (C++ Form2Factor)."""
    if a == 0:
        return 1
    if a == 1:
        return (x <= Lambda).to(x.dtype)
    exponent = {2: 20, 3: 10, 4: 6, 5: 4, 6: None}[int(a)]
    if exponent is None:  # a == 6: Gaussian
        return torch.exp(-np.log(2.0) * x * x / (Lambda * Lambda))
    return 1.0 / (1.0 + (x / Lambda) ** exponent)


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








class TorchPionCalculator_SchemeII: #p+q/2, p-q/2
    """Non-local diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Parameters mirror the validated pipeline (scripts/nonlocal_phaseshift.py):
    gap solution (sigma, omega), complex fugacities y = (y1, y2, y3) from the
    Polyakov roots, parameter-state constants (Lambda, Gs, m0), temperature T,
    chemical potential mu, and form-factor modes a_S, a_V, a_D.
    """

    def __init__(self, sigma, omega, l, lbar, Lambda, Gs, m0, T, mu,
                 a_S, a_V, a_D, Gv=None, Gd=None,
                 include_diag=False, include_mixed=True,
                 device='mps', N_p=384, N_k=64,
                 p_max=None, dz_deposit=1.0, z_deposit_max=13000.0,**kwargs):
        # z_deposit_max: |Omega| beyond ~13000 carries FD^2 ~ 1e-8 of the peak
        # weight; boxes fully outside the grid clamp to one bin and cancel
        # exactly, so a tighter domain halves the FFT/cumsum at no cost.
        self.device = device
        self.dtype = torch.float32 if device == 'mps' else torch.float64
        self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128

        self.sigma = sigma
        self.omega = omega
        self.l = float(np.real(l)) if float(np.real(l)) is not None else 0
        self.lbar = float(np.real(lbar)) if float(np.real(l)) is not None else 0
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
        Asymmetric frame: legs are p and p-P.
        """
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]

        arg_p  = p**2                              # |p|²
        arg_pq = p**2 + P**2 - 2 * p * P * k      # |p - P|²

        m_p  = self.m0 + self.sigma * form_factor(self.a_S, torch.sqrt(arg_p),  self.Lambda)
        m_pq = self.m0 + self.sigma * form_factor(self.a_S, torch.sqrt(arg_pq), self.Lambda)
        mu_p  = self.mu - self.omega * form_factor(self.a_V, torch.sqrt(arg_p),  self.Lambda)
        mu_pq = self.mu - self.omega * form_factor(self.a_V, torch.sqrt(arg_pq), self.Lambda)

        E_p  = torch.sqrt(arg_p  + m_p**2)
        E_pq = torch.sqrt(arg_pq + m_pq**2)

        term_geom = (p**2 - p * P * k + m_p * m_pq) / (E_p * E_pq)

        # Diquark form factor at midpoint momentum (Lorentz invariant choice)
        FD2_p = form_factor(self.a_S, p, self.Lambda)
        FD2_pq = form_factor(self.a_S, torch.sqrt(p**2 + P**2 - 2*p * P * k), self.Lambda)

            #2pi/(2pi)^3 * 3 * 2

        quad = (3 * 0.5 * (p**2 / np.pi**2) * (FD2_p*FD2_pq)
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])

        return {
            'E_p': E_p, 'E_pq': E_pq,
            'mu_p': mu_p, 'mu_pq': mu_pq,
            'term_geom': term_geom, 'quad': quad,
        }

    def _terms(self, kin, l, lbar):
        T = self.T
        Ep, Epq = kin['E_p'], kin['E_pq']
        mup, mupq = kin['mu_p'], kin['mu_pq']
        geom = kin['term_geom']

        l_t = torch.tensor(l, device=self.device, dtype=self.dtype)
        lbar_t = torch.tensor(lbar, device=self.device, dtype=self.dtype)

        def occupations(x):
            ex = torch.exp(torch.clamp(-x / T, min=-60.0, max=60.0))
            if self.l == 0.0 and self.lbar == 0.0:
                return ex**3 / (1.0 + ex**3)
            ex2 = ex * ex
            ex3 = ex2 * ex
            return (lbar_t * ex + 2.0 * l_t * ex2 + ex3) / (
                    1.0 + 3 * lbar_t * ex + 3 * l_t * ex2 + ex3)

        def occupations_bar(x):
            ex = torch.exp(torch.clamp(-x / T, min=-60.0, max=60.0))
            if self.l == 0.0 and self.lbar == 0.0:
                return ex**3 / (1.0 + ex**3)
            ex2 = ex * ex
            ex3 = ex2 * ex
            return (l_t * ex + 2.0 * lbar_t * ex2 + ex3) / (
                    1.0 + 3 * l_t * ex + 3 * lbar_t * ex2 + ex3)
        
        terms = []
        if self.include_diag:
            W = (occupations(-Ep - mup) - occupations(-Epq - mupq)) * (1.0 - geom)
            terms.append((W, Ep - Epq + mup - mupq))
            W = (occupations(Ep - mup) - occupations(Epq - mupq)) * (1.0 - geom)
            terms.append((W, -Ep + Epq + mup - mupq))
        if self.include_mixed:
            W = (occupations(-Ep - mup) - occupations(Epq - mupq)) * (1.0 + geom)
            terms.append((W, Ep + Epq + mup - mupq))
            W = (occupations(Ep - mup) - occupations(-Epq - mupq)) * (1.0 + geom)
            terms.append((W, -Ep - Epq + mup - mupq))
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
        key = (N_P, float(P[0]), float(P[-1]))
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

    def im_pi_deposit_grid(self, P_array):
        """ImPi on the full deposit grid: returns (z_deposit, ImPi (N_P, n_bins))."""
        rho = self._deposit(P_array)
        fft_lorentz, fft_pv = self._kernel_ffts()

        n_fft = self.n_fft
        rho_f = torch.fft.rfft(rho, n=n_fft, dim=1)

        conv = torch.fft.irfft(rho_f * fft_lorentz ,
                               n=n_fft, dim=1)[:, :self.n_bins]
        # I(z_n) = sum_m rho_bin[m] * mean_bin(K)(z_n - z_m): rho_bin is mass
        # per bin and the bin-averaged kernels carry the 1/dz, so `conv` IS
        # the integral — no extra bin-width factor.
        return self.z_deposit, conv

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

    def phase_shift_deposit_grid(self, P_array, z_window=None):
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
        delta = -torch.atan2(-im, 1.0 / (2.0 * self.Gs) - re_kk)
        return z_dep, delta













# NJL only
class TorchSigmaCalculator_SchemeII(TorchPionCalculator_SchemeII): #(p, p - q)
    """Non-local 0diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Memory optimized with P-chunking to prevent CUDA/MPS OOM at large N_p.
    """
    def _kinematics(self, P):
        """Non-local kinematics on the (P, p, k) grid.
        Asymmetric frame: legs are p and p-P.
        """
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]

        arg_p  = p**2                              # |p|²
        arg_pq = p**2 + P**2 - 2 * p * P * k      # |p - P|²

        m_p  = self.m0 + self.sigma * form_factor(self.a_S, torch.sqrt(arg_p),  self.Lambda)
        m_pq = self.m0 + self.sigma * form_factor(self.a_S, torch.sqrt(arg_pq), self.Lambda)
        mu_p  = self.mu - self.omega * form_factor(self.a_V, torch.sqrt(arg_p),  self.Lambda)
        mu_pq = self.mu - self.omega * form_factor(self.a_V, torch.sqrt(arg_pq), self.Lambda)

        E_p  = torch.sqrt(arg_p  + m_p**2)
        E_pq = torch.sqrt(arg_pq + m_pq**2)

        term_geom = (p**2 - p * P * k - m_p * m_pq) / (E_p * E_pq)

        # Diquark form factor at midpoint momentum (Lorentz invariant choice)
        FD_p = torch.sqrt(form_factor(self.a_S, p, self.Lambda))
        FD_pq = torch.sqrt(form_factor(self.a_S, torch.sqrt(p**2 + P**2 - 2*p * P * k), self.Lambda))

            #2pi/(2pi)^3 * 3 * 2

        quad = (3 * 0.5 * (p**2 / np.pi**2) * (FD_p*FD_pq)**2
                * self.p_weights[None, :, None] * self.k_weights[None, None, :])

        return {
            'E_p': E_p, 'E_pq': E_pq,
            'mu_p': mu_p, 'mu_pq': mu_pq,
            'term_geom': term_geom, 'quad': quad,
        }




# NJL only
class TorchDiquarkCalculator_NJL_SchemeII(TorchPionCalculator_SchemeII): #(p, p - q)
    """Non-local 0diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

    Memory optimized with P-chunking to prevent CUDA/MPS OOM at large N_p.
    """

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
        FD2_p = form_factor(self.a_S, p, self.Lambda)
        FD2_pq = form_factor(self.a_S, torch.sqrt(p**2 + P**2 - 2*p * P * k), self.Lambda)

            #2pi/(2pi)^3 * 2 *2 = 4pi/(8 pi^3) = 1/(2pi^2)   color factor
        quad = ((p**2 / np.pi**2) * FD2_p*FD2_pq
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
        
        terms = []
        if self.include_diag:
            W = (n_F(-Ep + mup) - n_F(-Em - mum)) * (1.0 - geom)
            terms.append((W, Ep - Em - mup - mum))
            W = (n_F(Ep + mup) - n_F(Em - mum)) * (1.0 - geom)
            terms.append((W, -Ep + Em - mup - mum))
        if self.include_mixed:
            W = (n_F(-Ep + mup) - n_F(Em - mum)) * (1.0 + geom)
            terms.append((W, Ep + Em - mup - mum))
            W = (n_F(Ep + mup) - n_F(-Em - mum)) * (1.0 + geom)
            terms.append((W, -Ep - Em - mup - mum))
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






# # Color-Averagine Approximation
# class TorchDeltaCalculator: #(p, p - q)
#     """Non-local 0diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

#     Memory optimized with P-chunking to prevent CUDA/MPS OOM at large N_p.
#     """

#     def __init__(self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
#                  a_S, a_V, a_D, Gd=None,
#                  include_diag=True, include_mixed=True,
#                  device='mps', N_p=384, N_k=64,
#                  p_max=None, dz_deposit=1.0, z_deposit_max=13000.0,
#                  chunk_size=8):
#         self.device = device
#         self.dtype = torch.float32 if device == 'mps' else torch.float64
#         self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128
#         self.sigma = sigma
#         self.omega = omega
#         self.y = [complex(v) for v in fugacities]
#         self.Lambda = Lambda
#         self.Gd = Gd if Gd is not None else Gs
#         self.m0 = m0
#         self.T = T
#         self.mu = mu
#         self.a_S, self.a_V, self.a_D = a_S, a_V, a_D
#         self.include_diag = include_diag
#         self.include_mixed = include_mixed
#         self.chunk_size = chunk_size
#         if p_max is None:
#             p_max = Lambda if self.a_S == 0 else 10000.0
#         p_split = min(3.0 * Lambda, p_max)
#         n_inner = (2 * N_p) // 3
#         if p_split >= p_max:
#             self.p_nodes, self.p_weights = gauss_legendre(0.0, p_max, N_p, device, self.dtype)
#         else:
#             p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
#             p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
#             self.p_nodes = torch.cat([p1, p2])
#             self.p_weights = torch.cat([w1, w2])
#         self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)
#         self.dz = dz_deposit
#         n_bins = int(2 * z_deposit_max / dz_deposit) + 1
#         self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins, device=device, dtype=self.dtype)
#         self.n_bins = n_bins
#         self.n_fft = 1 << (2 * n_bins - 1).bit_length()
#         self._kernels_fft = None
#         self._kin_cache_key = None
#         self._kin_cache = None

#     def _kinematics(self, P):
#         """Non-local kinematics on the (P, p, k) grid."""
#         p = self.p_nodes[None, :, None]
#         k = self.k_nodes[None, None, :]
#         P = P[:, None, None]
#         arg_p = p**2
#         arg_pq = p**2 + P**2 - 2 * p * P * k
#         q_p = torch.sqrt(arg_p)
#         q_pq = torch.sqrt(arg_pq)
#         m_p = self.m0 + self.sigma * form_factor(self.a_S, q_p, self.Lambda)
#         m_pq = self.m0 + self.sigma * form_factor(self.a_S, q_pq, self.Lambda)
#         mu_p = self.mu - self.omega * form_factor(self.a_V, q_p, self.Lambda)
#         mu_pq = self.mu - self.omega * form_factor(self.a_V, q_pq, self.Lambda)
#         E_p = torch.sqrt(arg_p + m_p**2)
#         E_pq = torch.sqrt(arg_pq + m_pq**2)
#         term_geom = (p**2 - p * P * k + m_p * m_pq) / (E_p * E_pq)
#         FD = form_factor(self.a_D, torch.sqrt(p**2 + 0.25*P * P - p * P * k ) , self.Lambda)
#             #2pi/(2pi)^3 * 2 = 4pi/(8 pi^3) = 1/(2pi^2)   color factor
#         quad = (0.5 * (p**2 / np.pi**2) * FD**2
#                 * self.p_weights[None, :, None] * self.k_weights[None, None, :])
#         return {
#             'E_p': E_p, 'E_pq': E_pq,
#             'mu_p': mu_p, 'mu_pq': mu_pq,
#             'term_geom': term_geom, 'quad': quad,
#         }

#     def _terms(self, kin, y1, y2):
#         """The four (diag/mixed) terms."""
#         T = self.T
#         Ep, Em = kin['E_p'], kin['E_pq']
#         mup, mum = kin['mu_p'], kin['mu_pq']
#         geom = kin['term_geom']
#         y1_t = torch.tensor(y1, device=self.device, dtype=self.complex_dtype)
#         y2_t = torch.tensor(y2, device=self.device, dtype=self.complex_dtype)
#         def occupations(x):
#             ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
#             return 1.0 / (ex / y1_t + 1.0) + 1.0 / (ex / y2_t + 1.0)
#         def occupations_bar(x):
#             ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
#             return 1.0 / (ex * y2_t + 1.0) + 1.0 / (ex * y1_t + 1.0)
#         terms = []
#         if self.include_diag:
#             W = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
#             terms.append((W, Ep - Em - mup - mum))
#             W = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
#             terms.append((W, -Ep + Em - mup - mum))
#         if self.include_mixed:
#             W = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
#             terms.append((W, Ep + Em - mup - mum))
#             W = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
#             terms.append((W, -Ep - Em - mup - mum))
#         return terms

#     def _scatter_linear(self, target, positions, values):
#         """Scatter `values` at continuous `positions` with linear binning."""
#         pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
#         idx = pos.floor()
#         frac = pos - idx
#         idx = idx.long()
#         N_P = target.shape[0]
#         idx = idx.reshape(N_P, -1)
#         frac = frac.reshape(N_P, -1)
#         values = values.reshape(N_P, -1)
#         target.scatter_add_(1, idx, values * (1 - frac))
#         target.scatter_add_(1, idx + 1, values * frac)

#     def _deposit(self, P_array, pair):
#         """Deposit quadrature-weighted Re(W), Im(W) as a density on the z grid."""
#         P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
#         N_P = len(P)
#         key = (N_P, float(P[0]), float(P[-1]))
#         if self._kin_cache_key != key or self._kin_cache is None:
#             self._kin_cache = self._kinematics(P)
#             self._kin_cache_key = key
#         kin = self._kin_cache
#         quad = kin['quad']
#         y1 = self.y[int(pair[0]) - 1]
#         y2 = self.y[int(pair[1]) - 1]
#         step_re = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
#         step_im = torch.zeros(N_P, self.n_bins, device=self.device, dtype=self.dtype)
#         positions, values_re, values_im = [], [], []
#         for W, Omega in self._terms(kin, y1, y2):
#             mid = 0.5 * (Omega[:, 1:, :] + Omega[:, :-1, :])
#             lo = torch.cat([Omega[:, :1, :], mid], dim=1)
#             hi = torch.cat([mid, Omega[:, -1:, :]], dim=1)
#             lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
#             hi = torch.maximum(hi, lo + 0.01 * self.dz)
#             height_re = (quad * W.real) / (hi - lo)
#             height_im = (quad * W.imag) / (hi - lo)
#             positions += [lo, hi]
#             values_re += [height_re, -height_re]
#             values_im += [height_im, -height_im]
#         pos = torch.cat([p.reshape(N_P, -1) for p in positions], dim=1)
#         self._scatter_linear(step_re, pos, torch.cat([v.reshape(N_P, -1) for v in values_re], dim=1))
#         self._scatter_linear(step_im, pos, torch.cat([v.reshape(N_P, -1) for v in values_im], dim=1))
#         rho_re = torch.cumsum(step_re, dim=1) * self.dz
#         rho_im = torch.cumsum(step_im, dim=1) * self.dz
#         return rho_re, rho_im

#     def _kernel_ffts(self):
#         """FFTs of the bin-averaged kernels on the (padded) deposit grid."""
#         if self._kernels_fft is not None:
#             return self._kernels_fft
#         n_fft = self.n_fft
#         j = torch.arange(n_fft, device=self.device, dtype=self.dtype)
#         f = torch.where(j < n_fft // 2, j, j - n_fft) * self.dz
#         half = self.dz / 2
#         k_lorentz = (torch.atan((f + half) / GAMMA_LORENTZ) - torch.atan((f - half) / GAMMA_LORENTZ)) / self.dz
#         k_pv = 0.5 * (torch.log((f + half)**2 + G_PRINCIPAL**2) - torch.log((f - half)**2 + G_PRINCIPAL**2)) / self.dz
#         self._kernels_fft = (torch.fft.rfft(k_lorentz), torch.fft.rfft(k_pv))
#         return self._kernels_fft

#     def im_pi_deposit_grid(self, P_array, pair="12"):
#         """ImPi on the full deposit grid with automatic P-chunking to prevent OOM."""
#         P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
#         N_P = len(P)
#         chunk_size = self.chunk_size
#         fft_lorentz, fft_pv = self._kernel_ffts()
#         n_fft = self.n_fft
#         if chunk_size is None or N_P <= chunk_size:
#             rho_re, rho_im = self._deposit(P, pair)
#             rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
#             rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)
#             conv = torch.fft.irfft(rho_re_f * fft_lorentz + rho_im_f * fft_pv, n=n_fft, dim=1)[:, :self.n_bins]
#             return self.z_deposit, conv
#         conv = torch.empty(N_P, self.n_bins, device=self.device, dtype=self.dtype)
#         for i in range(0, N_P, chunk_size):
#             P_chunk = P[i:i + chunk_size]
#             rho_re, rho_im = self._deposit(P_chunk, pair)
#             rho_re_f = torch.fft.rfft(rho_re, n=n_fft, dim=1)
#             rho_im_f = torch.fft.rfft(rho_im, n=n_fft, dim=1)
#             conv_chunk = torch.fft.irfft(rho_re_f * fft_lorentz + rho_im_f * fft_pv, n=n_fft, dim=1)[:, :self.n_bins]
#             conv[i:i + len(P_chunk)] = conv_chunk
#         return self.z_deposit, conv

#     def im_pi(self, z_grid, P_array, pair="12"):
#         """ImPi(z, P): (N_P, N_z) tensor at the requested z points."""
#         z_dep, im_dep = self.im_pi_deposit_grid(P_array, pair)
#         z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
#         pos = ((z - z_dep[0]) / self.dz).clamp(0, self.n_bins - 2)
#         idx = pos.floor().long()
#         frac = (pos - idx.to(self.dtype))[None, :]
#         return im_dep[:, idx] * (1 - frac) + im_dep[:, idx + 1] * frac

#     def re_pi_kk(self, z_grid, im_pi):
#         """Piecewise-linear Kramers-Kronig transform of ImPi on z_grid."""
#         z = torch.as_tensor(z_grid, device=self.device, dtype=self.dtype)
#         eps = 1e-9 if self.dtype == torch.float64 else 1e-2
#         dz_seg = z[1:] - z[:-1]
#         slope = (im_pi[:, 1:] - im_pi[:, :-1]) / dz_seg
#         offset = im_pi[:, :-1]
#         on_knot = torch.isclose(z[:, None], z[None, :], atol=eps).any(dim=1)
#         z_safe = torch.where(on_knot, z + eps, z)
#         d_right = z[None, 1:] - z_safe[:, None]
#         d_left = z[None, :-1] - z_safe[:, None]
#         log_ratio = torch.log(torch.abs(d_right / d_left))
#         base = (slope * dz_seg).sum(dim=1)
#         const_part = (offset - slope * z[None, :-1]) @ log_ratio.T
#         lin_part = (slope @ log_ratio.T) * z_safe[None, :]
#         re_kk = (base[:, None] + const_part + lin_part) / np.pi
#         return re_kk

#     def phase_shift(self, z_grid, P_array, pair="12"):
#         """delta(z, P) = -atan2(-ImPi, 1/(2 Gd) - RePi_KK): (N_P, N_z) tensor."""
#         im = self.im_pi(z_grid, P_array, pair)
#         re = self.re_pi_kk(z_grid, im)
#         return -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re)

#     def phase_shift_deposit_grid(self, P_array, pair="12", z_window=None):
#         """delta(z, P) on the full 1-MeV deposit grid, KK via FFT with chunking support."""
#         z_dep, im = self.im_pi_deposit_grid(P_array, pair)
#         if z_window is not None:
#             im = torch.where(z_dep.abs()[None, :] <= z_window, im, torch.zeros_like(im))
#         _, fft_pv = self._kernel_ffts()
#         im_f = torch.fft.rfft(im, n=self.n_fft, dim=1)
#         re_kk = -torch.fft.irfft(im_f * fft_pv, n=self.n_fft, dim=1)[:, :self.n_bins] * self.dz / np.pi
#         delta = -torch.atan2(-im, 1.0 / (2.0 * self.Gd) - re_kk)
#         return z_dep, delta
































# class TorchDeltaExactCalculator:
#     """Non-local diquark ImPi(z, P) and phase shift delta(z, P), batched over P.

#     Parameters mirror the validated pipeline (scripts/nonlocal_phaseshift.py):
#     gap solution (sigma, omega), complex fugacities y = (y1, y2, y3) from the
#     Polyakov roots, parameter-state constants (Lambda, Gs, m0), temperature T,
#     chemical potential mu, and form-factor modes a_S, a_V, a_D.
#     """

#     def __init__(self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
#                  a_S=5, a_V=5, a_D=5, Gd=None,
#                  include_diag=True, include_mixed=True,
#                  device='mps', N_p=384, N_k=64,
#                  p_max=10000.0, dz_deposit=1.0, z_deposit_max=13000.0):
#         # z_deposit_max: |Omega| beyond ~13000 carries FD^2 ~ 1e-8 of the peak
#         # weight; boxes fully outside the grid clamp to one bin and cancel
#         # exactly, so a tighter domain halves the FFT/cumsum at no cost.
#         self.device = device
#         self.dtype = torch.float32 if device == 'mps' else torch.float64
#         self.complex_dtype = torch.complex64 if device == 'mps' else torch.complex128

#         self.sigma = sigma
#         self.omega = omega
#         self.y = [complex(v) for v in fugacities]
#         self.Lambda = Lambda
#         self.Gd = Gd if Gd is not None else Gs
#         self.m0 = m0
#         self.T = T
#         self.mu = mu
#         self.a_S, self.a_V, self.a_D = a_S, a_V, a_D
#         self.include_diag = include_diag
#         self.include_mixed = include_mixed


#         # Radial grid: two Gauss-Legendre panels — the integrand decays like
#         # p^-6 beyond the form-factor scale, so most nodes go below 3*Lambda.
#         p_split = min(3.0 * Lambda, p_max)
#         n_inner = (2 * N_p) // 3
#         p1, w1 = gauss_legendre(0.0, p_split, n_inner, device, self.dtype)
#         p2, w2 = gauss_legendre(p_split, p_max, N_p - n_inner, device, self.dtype)
#         self.p_nodes = torch.cat([p1, p2])
#         self.p_weights = torch.cat([w1, w2])

#         # Angular grid on [-1, 1]
#         self.k_nodes, self.k_weights = gauss_legendre(-1.0, 1.0, N_k, device, self.dtype)

#         # Uniform z-deposit grid covering the full range of Omega
#         self.dz = dz_deposit
#         n_bins = int(2 * z_deposit_max / dz_deposit) + 1
#         self.z_deposit = torch.linspace(-z_deposit_max, z_deposit_max, n_bins,
#                                         device=device, dtype=self.dtype)
#         self.n_bins = n_bins
#         # Pad the convolution FFT to a power of two: the natural size
#         # 2*n_bins typically has large prime factors (Bluestein, ~10x slower).
#         self.n_fft = 1 << (2 * n_bins - 1).bit_length()

#         self._kernel_pv_fft = None  # built lazily (depends only on the grid)
#         # Kinematics are fugacity-pair independent: cache per P-grid so the
#         # three pair evaluations at fixed (T, mu) share one computation.
#         self._kin_cache_key = None
#         self._kin_cache = None

#     # ------------------------------------------------------------------
#     # Kinematics and integrand weight (torch translation of
#     # PolarizationKinematicsSym + inner_integrand_Im_Diquark4)
#     # ------------------------------------------------------------------

#     def _kinematics(self, P):
#         """Non-local kinematics on the (P, p, k) grid.

#         P : (N_P,) tensor. Returns dict of (N_P, N_p, N_k) tensors.
#         """
#         p = self.p_nodes[None, :, None]
#         k = self.k_nodes[None, None, :]
#         P = P[:, None, None]

#         arg_plus = p**2 + 0.25 * P**2 + p * P * k    # |p + P/2|^2
#         arg_minus = p**2 + 0.25 * P**2 - p * P * k   # |p - P/2|^2
#         q_plus = torch.sqrt(arg_plus)
#         q_minus = torch.sqrt(arg_minus)

#         # Non-local mass and effective chemical potential on each leg
#         m_plus = self.m0 + self.sigma * form_factor(self.a_S, q_plus, self.Lambda)
#         m_minus = self.m0 + self.sigma * form_factor(self.a_S, q_minus, self.Lambda)
#         mu_plus = self.mu - self.omega * form_factor(self.a_V, q_plus, self.Lambda)
#         mu_minus = self.mu - self.omega * form_factor(self.a_V, q_minus, self.Lambda)

#         E_plus = torch.sqrt(arg_plus + m_plus**2)
#         E_minus = torch.sqrt(arg_minus + m_minus**2)

#         # Geometry factor and diquark form factor (depends on p only)
#         term_geom = (p**2 - P**2 / 4 + m_plus * m_minus) / (E_plus * E_minus)
#         FD = form_factor(self.a_D, p, self.Lambda)

#         #phi-angle * Flavour / momentum  , pi from imaginary accounted in lorentz form
#         #2pi * 2 / (2pi)^3 = 1/2pi^2

#         #Nambu factor cancels out with Gd 

#         # p^2/pi^2 prefactor and all quadrature weights fused in one place
#         quad = (0.5 * (p**2 / np.pi**2) * FD**2
#                 * self.p_weights[None, :, None] * self.k_weights[None, None, :])

#         return {
#             'E_plus': E_plus, 'E_minus': E_minus,
#             'mu_plus': mu_plus, 'mu_minus': mu_minus,
#             'term_geom': term_geom, 'quad': quad,
#         }

#     def _terms(self, kin, y1, y2):
#         """The four (diag/mixed) terms: (weight W, energy Omega) pairs.

#         Each term contributes  W(p,k) * Kern(z - Omega(p,k)); W is complex.
#         Matches add_term(...) calls in inner_integrand_Im_Diquark4 with
#         f2 = z - Omega.
#         """
#         T = self.T
#         Ep, Em = kin['E_plus'], kin['E_minus']
#         mup, mum = kin['mu_plus'], kin['mu_minus']
#         geom = kin['term_geom']

#         y1_t = torch.tensor(y1, device=self.device, dtype=self.complex_dtype)
#         y2_t = torch.tensor(y2, device=self.device, dtype=self.complex_dtype)

#         def occupations(x):
#             """n(x, 1/y1) + n(x, 1/y2) — the n1-type sum in the C++ code."""
#             ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
#             return 1.0 / (ex / y1_t + 1.0) + 1.0 / (ex / y2_t + 1.0)

#         def occupations_bar(x):
#             """n(x, y2) + n(x, y1) — the n2-type sum."""
#             ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
#             return 1.0 / (ex * y2_t + 1.0) + 1.0 / (ex * y1_t + 1.0)

#         phi1 = T * torch.angle(y1_t)
#         phi2 = T * torch.angle(y2_t)
#         phi_sum = phi1 + phi2

#         terms = []
#         if self.include_diag:
#             # (--): f2 = z + mu+ + mu- - E+ + E-   ->  Omega = E+ - E- - mu+ - mu-
#             W = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
#             terms.append((W, Ep - Em - mup - mum + 1j*phi_sum))
#             # (++): Omega = -E+ + E- - mu+ - mu-
#             W = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
#             terms.append((W, -Ep + Em - mup - mum + 1j*phi_sum))
#         if self.include_mixed:
#             # (-+): f2 = z + mu+ + mu- - E+ - E-   ->  Omega = E+ + E- - mu+ - mu-
#             W = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
#             terms.append((W, Ep + Em - mup - mum + 1j*phi_sum))
#             # (+-): Omega = -(E+ + E-) - mu+ - mu-
#             W = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
#             terms.append((W, -Ep - Em - mup - mum + 1j*phi_sum))
#         return terms

#     # ------------------------------------------------------------------
#     # Deposit + convolution
#     # ------------------------------------------------------------------

#     def _scatter_linear(self, target, positions, values):
#         """Scatter `values` at continuous `positions` with linear binning."""
#         pos = ((positions - self.z_deposit[0]) / self.dz).clamp(0, self.n_bins - 2)
#         idx = pos.floor()
#         frac = pos - idx
#         idx = idx.long()
#         N_P = target.shape[0]
#         idx = idx.reshape(N_P, -1)
#         frac = frac.reshape(N_P, -1)
#         values = values.reshape(N_P, -1)
#         target.scatter_add_(1, idx, values * (1 - frac))
#         target.scatter_add_(1, idx + 1, values * frac)


#     def _deposit(self, P_array, pair):
#         """Deposit the real part of Omega while retaining the constant
#         imaginary Polyakov shift for the PV kernel.

#         Returns
#         -------
#         rho : complex tensor
#             Spectral weight deposited versus Re(Omega).
#         phi_sum : scalar tensor
#             Imaginary Polyakov shift appearing in Omega.
#         """
#         P = torch.as_tensor(
#             P_array,
#             device=self.device,
#             dtype=self.dtype
#         )

#         N_P = len(P)

#         key = (N_P, float(P[0]), float(P[-1]))

#         if self._kin_cache_key != key or self._kin_cache is None:
#             self._kin_cache = self._kinematics(P)
#             self._kin_cache_key = key

#         kin = self._kin_cache
#         quad = kin['quad']

#         y1 = self.y[int(pair[0]) - 1]
#         y2 = self.y[int(pair[1]) - 1]

#         y1_t = torch.tensor(
#             y1, device=self.device, dtype=self.complex_dtype
#         )
#         y2_t = torch.tensor(
#             y2, device=self.device, dtype=self.complex_dtype
#         )

#         phi1 = self.T * torch.angle(y1_t)
#         phi2 = self.T * torch.angle(y2_t)
#         phi_sum = phi1 + phi2

#         step = torch.zeros(
#             N_P,
#             self.n_bins,
#             device=self.device,
#             dtype=self.complex_dtype
#         )

#         positions = []
#         values = []

#         for W, Omega in self._terms(kin, y1, y2):

#             # Omega = Omega_R + i phi_sum
#             #
#             # Only Omega_R determines where the spectral weight is
#             # deposited on the real z axis.  phi_sum is retained separately
#             # and inserted into the complex PV kernel.
#             Omega_R = Omega.real

#             mid = 0.5 * (
#                 Omega_R[:, 1:, :] +
#                 Omega_R[:, :-1, :]
#             )

#             lo = torch.cat(
#                 [Omega_R[:, :1, :], mid],
#                 dim=1
#             )

#             hi = torch.cat(
#                 [mid, Omega_R[:, -1:, :]],
#                 dim=1
#             )

#             lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)

#             hi = torch.maximum(
#                 hi,
#                 lo + 0.01 * self.dz
#             )

#             height = (quad * W) / (hi - lo)

#             positions += [lo, hi]
#             values += [height, -height]

#         pos = torch.cat(
#             [p.reshape(N_P, -1) for p in positions],
#             dim=1
#         )

#         values = torch.cat(
#             [v.reshape(N_P, -1) for v in values],
#             dim=1
#         )

#         self._scatter_linear(step, pos, values)

#         rho = torch.cumsum(step, dim=1) * self.dz

#         return rho, phi_sum


#     def _kernel_fft_pv(self, phi_sum):
#         """FFT of the bin-averaged retarded kernel

#             K(x) = -1 / (x - i*phi_sum + i*eps)

#         corresponding to

#             1 / (z - Omega + i eps)

#         with

#             Omega = Omega_R + i*phi_sum.
#         """
#         n_fft = self.n_fft

#         j = torch.arange(
#             n_fft,
#             device=self.device,
#             dtype=self.dtype
#         )

#         f = torch.where(
#             j < n_fft // 2,
#             j,
#             j - n_fft
#         ) * self.dz

#         half = self.dz / 2

#         eps = 1e-8

#         # Omega = Omega_R + i phi_sum
#         #
#         # z - Omega + i eps
#         # = z - Omega_R - i phi_sum + i eps
#         #
#         z1 = (
#             f - half - 1j * phi_sum
#         ).to(self.complex_dtype) + 1j * eps

#         z2 = (
#             f + half - 1j * phi_sum
#         ).to(self.complex_dtype) + 1j * eps

#         # Bin average of 1/(x - i phi_sum + i eps)
#         kernel = (
#             torch.log(z2) - torch.log(z1)
#         ) / self.dz

#         # Keep the same overall sign convention as your previous kernel.
#         kernel = -kernel

#         return torch.fft.fft(kernel)

    
#     # def _deposit(self, P_array, pair):
#     #     """Deposit quadrature-weighted Re(W), Im(W) as a density on the z grid.

#     #     Each (p, k) node carries integrated weight quad*W concentrated at
#     #     z' = Omega(p, k). Point (spike) deposition would leave gaps between
#     #     nodes that the narrow Lorentzian kernel falls into, so instead each
#     #     node's mass is spread as a BOX over its local Omega-cell — the
#     #     interval between the midpoints to its p-neighbours (at fixed k).
#     #     Boxes are accumulated as +/- step functions and turned into a
#     #     density with a cumulative sum: exact piecewise-constant density
#     #     for any bin size, with resolution automatically matching the
#     #     quadrature resolution.

#     #     Returns rho_re, rho_im of shape (N_P, n_bins) — mass per bin.
#     #     """
#     #     P = torch.as_tensor(P_array, device=self.device, dtype=self.dtype)
#     #     N_P = len(P)
#     #     key = (N_P, float(P[0]), float(P[-1]))
#     #     if self._kin_cache_key != key or self._kin_cache is None:
#     #         self._kin_cache = self._kinematics(P)
#     #         self._kin_cache_key = key
#     #     kin = self._kin_cache
#     #     quad = kin['quad']  # (1, N_p, N_k), broadcasts against W

#     #     y1 = self.y[int(pair[0]) - 1]
#     #     y2 = self.y[int(pair[1]) - 1]

#     #     step = torch.zeros(
#     #         N_P,
#     #         self.n_bins,
#     #         device=self.device,
#     #         dtype=self.complex_dtype
#     #     )

#     #     positions = []
#     #     values = []

#     #     for W, Omega in self._terms(kin, y1, y2):
#     #         # Omega is complex:
#     #         # Omega = Omega_R + i Omega_I
#     #         #
#     #         # Omega_I is constant, so deposit along Omega_R.
#     #         Omega_R = Omega.real

#     #         mid = 0.5 * (
#     #             Omega_R[:, 1:, :] + Omega_R[:, :-1, :]
#     #         )

#     #         lo = torch.cat(
#     #             [Omega_R[:, :1, :], mid], dim=1
#     #         )
#     #         hi = torch.cat(
#     #             [mid, Omega_R[:, -1:, :]], dim=1
#     #         )

#     #         lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)

#     #         hi = torch.maximum(
#     #             hi,
#     #             lo + 0.01 * self.dz
#     #         )

#     #         # W remains fully complex
#     #         height = (quad * W) / (hi - lo)

#     #         positions += [lo, hi]
#     #         values += [height, -height]

#     #     pos = torch.cat(
#     #         [p.reshape(N_P, -1) for p in positions],
#     #         dim=1
#     #     )

#     #     values = torch.cat(
#     #         [v.reshape(N_P, -1) for v in values],
#     #         dim=1
#     #     )

#     #     self._scatter_linear(step, pos, values)

#     #     rho = torch.cumsum(step, dim=1) * self.dz

#     #     return rho



#     # def _kernel_fft_pv(self):
#     #     if self._kernel_pv_fft is not None:
#     #         return self._kernel_pv_fft

#     #     n_fft = self.n_fft

#     #     j = torch.arange(
#     #         n_fft,
#     #         device=self.device,
#     #         dtype=self.dtype
#     #     )

#     #     # Real z - Omega differences on the periodic FFT grid
#     #     f = torch.where(
#     #         j < n_fft // 2,
#     #         j,
#     #         j - n_fft
#     #     ) * self.dz

#     #     # Retarded prescription:
#     #     #
#     #     #       1
#     #     #   -----------
#     #     #   z - Omega + i eps
#     #     #
#     #     # with eps -> 0^+
#     #     eps = 10

#     #     f = f.to(self.complex_dtype) + 1j * eps

#     #     # Direct kernel
#     #     k_pv = -1.0 / f

#     #     self._kernel_pv_fft = torch.fft.fft(k_pv)

#     #     return self._kernel_pv_fft


#     # def _kernel_fft_pv(self):
#     #     if self._kernel_pv_fft is not None:
#     #         return self._kernel_pv_fft

#     #     n_fft = self.n_fft

#     #     j = torch.arange(
#     #         n_fft,
#     #         device=self.device,
#     #         dtype=self.dtype,
#     #     )

#     #     # Signed z - Omega coordinate on the periodic FFT grid
#     #     f = torch.where(
#     #         j < n_fft // 2,
#     #         j,
#     #         j - n_fft,
#     #     ) * self.dz

#     #     half = self.dz / 2

#     #     # Retarded prescription:
#     #     #
#     #     #       1
#     #     # ----------------
#     #     # z - Omega + i eps
#     #     #
#     #     eps = 1e-1

#     #     z1 = (
#     #         f - half
#     #     ).to(self.complex_dtype) + 1j * eps

#     #     z2 = (
#     #         f + half
#     #     ).to(self.complex_dtype) + 1j * eps

#     #     # Exact bin average of 1/(x + i eps)
#     #     kernel = (
#     #         torch.log(z2) - torch.log(z1)
#     #     ) / self.dz

#     #     self._kernel_pv_fft = torch.fft.fft(-kernel)

#     #     return self._kernel_pv_fft

#     # def pi_deposit_grid(self, P_array, pair="12"):

#     #     rho = self._deposit(P_array, pair)   # complex rho

#     #     fft_pv = self._kernel_fft_pv()

#     #     rho_f = torch.fft.fft(
#     #         rho,
#     #         n=self.n_fft,
#     #         dim=1
#     #     )

#     #     Pi = torch.fft.ifft(
#     #         rho_f * fft_pv,
#     #         n=self.n_fft,
#     #         dim=1
#     #     )[:, :self.n_bins]

#     #     return self.z_deposit, Pi



#     def pi_deposit_grid(self, P_array, pair="12"):

#         rho, phi_sum = self._deposit(P_array, pair)

#         fft_pv = self._kernel_fft_pv(phi_sum)

#         rho_f = torch.fft.fft(
#             rho,
#             n=self.n_fft,
#             dim=1
#         )

#         Pi = torch.fft.ifft(
#             rho_f * fft_pv,
#             n=self.n_fft,
#             dim=1
#         )[:, :self.n_bins]

#         return self.z_deposit, Pi

#     def im_pi(self, z_grid, P_array, pair="12"):
#         """Imaginary part of Pi(z,P) at requested z points."""

#         z_dep, Pi_dep = self.pi_deposit_grid(P_array, pair)

#         z = torch.as_tensor(
#             z_grid,
#             device=self.device,
#             dtype=self.dtype
#         )

#         pos = ((z - z_dep[0]) / self.dz).clamp(
#             0, self.n_bins - 2
#         )

#         idx = pos.floor().long()
#         frac = (pos - idx.to(self.dtype))[None, :]

#         Pi = (
#             Pi_dep[:, idx] * (1 - frac)
#             + Pi_dep[:, idx + 1] * frac
#         )

#         return Pi.imag


#     def re_pi(self, z_grid, P_array, pair="12"):
#         """Real part of Pi(z,P) at requested z points."""

#         z_dep, Pi_dep = self.pi_deposit_grid(P_array, pair)

#         z = torch.as_tensor(
#             z_grid,
#             device=self.device,
#             dtype=self.dtype
#         )

#         pos = ((z - z_dep[0]) / self.dz).clamp(
#             0, self.n_bins - 2
#         )

#         idx = pos.floor().long()
#         frac = (pos - idx.to(self.dtype))[None, :]

#         Pi = (
#             Pi_dep[:, idx] * (1 - frac)
#             + Pi_dep[:, idx + 1] * frac
#         )

#         return Pi.real

#     def phase_shift_deposit_grid(self, P_array, pair="12", z_window=None):
#         z_dep, Pi = self.pi_deposit_grid(P_array, pair)

#         if z_window is not None:
#             mask = z_dep.abs() <= z_window
#             Pi = torch.where(
#                 mask[None, :],
#                 Pi,
#                 torch.zeros_like(Pi)
#             )

#         re = Pi.real
#         im = Pi.imag

#         delta = -torch.atan2(
#             -im,
#             1.0 / (2.0 * self.Gd) - re
#         )

#         return z_dep, delta










# import torch
# import numpy as np

class TorchDiquarkDiscontinuityCalculator_SchemeII:
    """
    Non-local diquark polarization functions Pi_1 and Pi_2 and
    the diquark discontinuity: DiscDiquark(z,P) = (1/i) log[D_+(z,P) / D_-(z,P)]
    """

    def __init__(
        self, sigma, omega, fugacities, Lambda, Gs, m0, T, mu,
        a_S, a_V, a_D, Gd=None, include_diag=False, include_mixed=True,
        device='mps', N_p=384, N_k=64, p_max=None, dz_deposit=1.0,
        z_deposit_max=13000.0, chunk_size=64,**kwargs
    ):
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

        self.a_S = a_S
        self.a_V = a_V
        self.a_D = a_D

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
        self.n_fft = 1 << (2 * n_bins - 1).bit_length()

        self._kernels_fft = None
        self._kin_cache_key = None
        self._kin_cache = None

    def _kinematics(self, P):
        p = self.p_nodes[None, :, None]
        k = self.k_nodes[None, None, :]
        P = P[:, None, None]

        arg_plus = p**2 + 0.25 * P**2 + p * P * k
        arg_minus = p**2 + 0.25 * P**2 - p * P * k
        q_plus = torch.sqrt(arg_plus)
        q_minus = torch.sqrt(arg_minus)

        m_plus = self.m0 + self.sigma * form_factor(self.a_S, q_plus, self.Lambda)
        m_minus = self.m0 + self.sigma * form_factor(self.a_S, q_minus, self.Lambda)
        mu_plus = self.mu - self.omega * form_factor(self.a_V, q_plus, self.Lambda)
        mu_minus = self.mu - self.omega * form_factor(self.a_V, q_minus, self.Lambda)

        E_plus = torch.sqrt(arg_plus + m_plus**2)
        E_minus = torch.sqrt(arg_minus + m_minus**2)
        term_geom = (p**2 - P**2 / 4 + m_plus * m_minus) / (E_plus * E_minus)
        # FD2_p = form_factor(self.a_D, p, self.Lambda)
        # FD2_pq = form_factor(self.a_D, torch.sqrt(p**2 + P**2 - 2*p * P * k), self.Lambda)

        FD2_p = form_factor(self.a_D, torch.sqrt( p**2 + 0.25 * P**2 + p * P * k), self.Lambda)
        FD2_pq = form_factor(self.a_D, torch.sqrt( p**2 + 0.25 * P**2 - p * P * k), self.Lambda)
        quad = 0.25 * (p**2 / np.pi**2) * FD2_p*FD2_pq * self.p_weights[None, :, None] * self.k_weights[None, None, :]

        return {
            'E_plus': E_plus, 'E_minus': E_minus, 'mu_plus': mu_plus,
            'mu_minus': mu_minus, 'term_geom': term_geom, 'quad': quad,
        }

    def _terms(self, kin, y1, y2):
        T = self.T
        Ep, Em = kin['E_plus'], kin['E_minus']
        mup, mum = kin['mu_plus'], kin['mu_minus']
        geom = kin['term_geom']

        y1_t = torch.tensor(y1, device=self.device, dtype=self.complex_dtype)
        y2_t = torch.tensor(y2, device=self.device, dtype=self.complex_dtype)

        def occupations(x):
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return (1.0 / (ex / y1_t + 1.0) + 1.0 / (ex / y2_t + 1.0))

        def occupations_bar(x):
            ex = torch.exp(torch.clamp(x / T, min=-60.0, max=60.0)).to(self.complex_dtype)
            return (1.0 / (ex * y2_t + 1.0) + 1.0 / (ex * y1_t + 1.0))

        terms = []
        if self.include_diag:
            W1 = (occupations(-Ep + mup) - occupations_bar(-Em - mum)) * (1.0 - geom)
            terms.append((W1, Ep - Em - mup - mum))
            W2 = (occupations(Ep + mup) - occupations_bar(Em - mum)) * (1.0 - geom)
            terms.append((W2, -Ep + Em - mup - mum))

        if self.include_mixed:
            W3 = (occupations(-Ep + mup) - occupations_bar(Em - mum)) * (1.0 + geom)
            terms.append((W3, Ep + Em - mup - mum))
            W4 = (occupations(Ep + mup) - occupations_bar(-Em - mum)) * (1.0 + geom)
            terms.append((W4, -Ep - Em - mup - mum))

        return terms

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
        key = (N_P, float(P[0]), float(P[-1]))

        if self._kin_cache_key != key or self._kin_cache is None:
            self._kin_cache = self._kinematics(P)
            self._kin_cache_key = key

        kin, quad = self._kin_cache, self._kin_cache['quad']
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

            height_re = quad * W.real / (hi - lo)
            height_im = quad * W.imag / (hi - lo)

            positions += [lo, hi]
            values_re += [height_re, -height_re]
            values_im += [height_im, -height_im]

        pos = torch.cat([p.reshape(N_P, -1) for p in positions], dim=1)
        val_re = torch.cat([v.reshape(N_P, -1) for v in values_re], dim=1)
        val_im = torch.cat([v.reshape(N_P, -1) for v in values_im], dim=1)

        self._scatter_linear(step_re, pos, val_re)
        self._scatter_linear(step_im, pos, val_im)

        rho_re = torch.cumsum(step_re, dim=1) * self.dz
        rho_im = torch.cumsum(step_im, dim=1) * self.dz
        return rho_re, rho_im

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
        
    def pi12(self, z_grid, P_array, pair="12"):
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





# import numpy as np
# import matplotlib.pyplot as plt


# import nonlocal_phaseshift as nl

# def solve_point(T, mu, aS=5,aV=5,aD=5 , gv=1e-4, gd=1.0,
#                 T0=270.0, warm_start=None, polyakov=True):
#     """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""

#     # aS determines the parameter-state
#     state = str(int(round(float(aS))))

#     if state not in nl.variable_map:
#         raise ValueError(
#             f"Invalid aS={aS}. Available states: "
#             f"{sorted(nl.variable_map.keys())}"
#         )

#     nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[state]
#     nl.Gv = gv * nl.Gs
#     nl.Gd = gd * nl.Gs


#     if polyakov:
#         # PNJL
#         x = np.asarray(
#             nl.Pot_Sol(T, mu, T0, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
#             dtype=float
#         )

#     else:
#         # NJL: append fixed Polyakov values
#         # Pot_Sol_NJL returns [sigma, omega]
#         x = np.asarray(
#             nl.Pot_Sol_NJL(T, mu,a1=aS, a2=aV, a3=aD, warm_start=warm_start),
#             dtype=float
#         )

#     if len(x) == 2:
#         sigma, omega = x
#         x = np.array([1.0, 1.0, sigma, omega])


#     l, lbar, sigma, omega = x

#     y = [complex(v) for v in nl.roots(l, lbar)]

#     return dict(
#         sigma=sigma,
#         omega=omega,
#         l=l,
#         lbar=lbar,
#         fugacities=y,
#         Lambda=nl.Lamba_CutOff,
#         Gs=nl.Gs,
#         m0=nl.m0,
#         T=T,
#         mu=mu,
#         Gd=nl.Gd,
#         a_S=aS,
#         a_V=aV,
#         a_D=aD,
#     ), x


# import numpy as np
# import matplotlib.pyplot as plt


# # ==============================================================
# # MAIN
# # ==============================================================


# def bose_weight_normal(z, T):
#     """
#     Vacuum-subtracted Bose weight over the full real axis.

#     For z > 0:
#         n(z, y) = 1 / (exp(z/T) * y - 1)

#     For z < 0:
#         -n(-z, 1/y) = -1 / (exp(-z/T) / y - 1)
#     """

#     abs_z = z.abs()


#     ex = torch.exp(torch.clamp(abs_z / T, max=60.0))

#     w = torch.sign(z) / (ex - 1.0)

#     # guards
#     w = torch.where(
#         torch.isfinite(w.real),
#         w,
#         torch.zeros_like(w)
#     )

#     w = torch.where(
#         w.abs() > 1e10,
#         torch.zeros_like(w),
#         w
#     )

#     return w




# def bose_weight(z, T, y_prod, device, cdtype):
#     """
#     Vacuum-subtracted Bose weight over the full real axis.

#     For z > 0:
#         n(z, y) = 1 / (exp(z/T) * y - 1)

#     For z < 0:
#         -n(-z, 1/y) = -1 / (exp(-z/T) / y - 1)
#     """
#     y = torch.tensor(y_prod, device=device, dtype=cdtype)

#     abs_z = z.abs()

#     # z > 0: use y
#     # z < 0: use 1/y
#     y_eff = torch.where(
#         z >= 0,
#         y,
#         1.0 / y
#     )

#     ex = torch.exp(torch.clamp(abs_z / T, max=60.0)).to(cdtype)

#     w = torch.sign(z).to(cdtype) / (ex * y_eff - 1.0)

#     # guards
#     w = torch.where(
#         torch.isfinite(w.real) & torch.isfinite(w.imag),
#         w,
#         torch.zeros_like(w)
#     )

#     w = torch.where(
#         w.abs() > 1e10,
#         torch.zeros_like(w),
#         w
#     )

#     return w














# import numpy as np
# import torch
# import matplotlib.pyplot as plt

# # --------------------------------------------------
# # Parameters
# # --------------------------------------------------
# sigma = 20
# omega = 0
# l = 1
# lbar = 1
# Lambda = 650
# Gs = 5e-5
# m0 = 5.5
# T = 350
# mu = 0

# a_S = 5
# a_V = 5
# a_D = 5

# q_values = [0, 1000, 2000, 5000]

# # --------------------------------------------------
# # Common calculator parameters
# # --------------------------------------------------
# common_params = dict(
#     sigma=sigma,
#     omega=omega,
#     l=l,
#     lbar=lbar,
#     Lambda=Lambda,
#     Gs=Gs,
#     m0=m0,
#     T=T,
#     mu=mu,
#     a_S=a_S,
#     a_V=a_V,
#     a_D=a_D,
#     Gv=Gv if 'Gv' in globals() else None,
#     Gd=Gd if 'Gd' in globals() else None,
#     include_diag=True,
#     include_mixed=True,
#     device='cuda',
#     N_p=384,
#     N_k=64,
# )

# # --------------------------------------------------
# # Initialize both calculators
# # --------------------------------------------------
# calc_scheme2 = TorchPionCalculator_SchemeII(
#     **common_params,
#     dz_deposit=1.0,
#     z_deposit_max=13000.0,
# )

# calc_standard = TorchPionCalculator(**common_params)

# # --------------------------------------------------
# # Energy grid
# # --------------------------------------------------
# z_grid = np.linspace(0.0, 4000.0, 2000)

# z_tensor = torch.as_tensor(
#     z_grid,
#     device=calc_scheme2.device,
#     dtype=calc_scheme2.dtype,
# )

# q_tensor = torch.as_tensor(
#     q_values,
#     device=calc_scheme2.device,
#     dtype=calc_scheme2.dtype,
# )

# # --------------------------------------------------
# # Calculate ImPi, RePi and phase shift
# # --------------------------------------------------
# def calculate_observables(calc, z, q):
#     with torch.no_grad():
#         im_pi = calc.im_pi(z, q)
#         re_pi = calc.re_pi_kk(z, im_pi)

#         delta = -torch.atan2(
#             -im_pi,
#             1.0 / (2.0 * calc.Gs) - re_pi,
#         )

#     return (
#         im_pi.detach().cpu().numpy(),
#         re_pi.detach().cpu().numpy(),
#         delta.detach().cpu().numpy(),
#     )


# im_scheme2, re_scheme2, delta_scheme2 = calculate_observables(
#     calc_scheme2, z_tensor, q_tensor
# )

# im_standard, re_standard, delta_standard = calculate_observables(
#     calc_standard, z_tensor, q_tensor
# )

# # --------------------------------------------------
# # Plot 1: Imaginary part
# # --------------------------------------------------
# fig, axes = plt.subplots(1, len(q_values), figsize=(14, 5), sharey=False)

# for i, q in enumerate(q_values):
#     axes[i].plot(
#         z_grid, im_standard[i],
#         label='TorchPionCalculator',
#         linewidth=2,
#     )
#     axes[i].plot(
#         z_grid, im_scheme2[i],
#         '--',
#         label='TorchPionCalculator_SchemeII',
#         linewidth=2,
#     )

#     axes[i].set_title(fr'$q={q}\ \mathrm{{MeV}}$')
#     axes[i].set_xlabel(r'$z\ [\mathrm{MeV}]$')
#     axes[i].set_ylabel(r'$\mathrm{Im}\,\Pi(z,q)$')
#     axes[i].grid(alpha=0.3)
#     axes[i].legend()

# fig.suptitle(r'Comparison of $\mathrm{Im}\,\Pi(z,q)$', fontsize=15)
# fig.tight_layout()
# plt.show()

# # --------------------------------------------------
# # Plot 2: Real part
# # --------------------------------------------------
# fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

# for i, q in enumerate(q_values):
#     axes[i].plot(
#         z_grid, re_standard[i],
#         label='TorchPionCalculator',
#         linewidth=2,
#     )
#     axes[i].plot(
#         z_grid, re_scheme2[i],
#         '--',
#         label='TorchPionCalculator_SchemeII',
#         linewidth=2,
#     )

#     axes[i].set_title(fr'$q={q}\ \mathrm{{MeV}}$')
#     axes[i].set_xlabel(r'$z\ [\mathrm{MeV}]$')
#     axes[i].set_ylabel(r'$\mathrm{Re}\,\Pi(z,q)$')
#     axes[i].grid(alpha=0.3)
#     axes[i].legend()

# fig.suptitle(r'Comparison of $\mathrm{Re}\,\Pi(z,q)$', fontsize=15)
# fig.tight_layout()
# plt.show()

# # --------------------------------------------------
# # Plot 3: Phase shift
# # --------------------------------------------------
# fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

# for i, q in enumerate(q_values):
#     axes[i].plot(
#         z_grid, delta_standard[i],
#         label='TorchPionCalculator',
#         linewidth=2,
#     )
#     axes[i].plot(
#         z_grid, delta_scheme2[i],
#         '--',
#         label='TorchPionCalculator_SchemeII',
#         linewidth=2,
#     )

#     axes[i].set_title(fr'$q={q}\ \mathrm{{MeV}}$')
#     axes[i].set_xlabel(r'$z\ [\mathrm{MeV}]$')
#     axes[i].set_ylabel(r'$\delta(z,q)\ [\mathrm{rad}]$')
#     axes[i].grid(alpha=0.3)
#     axes[i].legend()

# fig.suptitle('Comparison of Pion Phase Shifts', fontsize=15)
# fig.tight_layout()
# plt.show()








import numpy as np
import matplotlib.pyplot as plt


import nonlocal_phaseshift as nl

def solve_point(T, mu, aS=5,aV=5,aD=5 , gv=1e-4, gd=1.0,
                T0=270.0, warm_start=None, polyakov=True):
    """Gap solution + fugacities at (T, mu). Returns dict of calculator args."""

    # aS determines the parameter-state
    state = str(int(round(float(aS))))

    if state not in nl.variable_map:
        raise ValueError(
            f"Invalid aS={aS}. Available states: "
            f"{sorted(nl.variable_map.keys())}"
        )

    nl.Lamba_CutOff, nl.Gs, nl.m0 = nl.variable_map[state]
    nl.Gv = gv * nl.Gs
    nl.Gd = gd * nl.Gs


    if polyakov:
        # PNJL
        x = np.asarray(
            nl.Pot_Sol(T, mu, T0, a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    else:
        # NJL: append fixed Polyakov values
        # Pot_Sol_NJL returns [sigma, omega]
        x = np.asarray(
            nl.Pot_Sol_NJL(T, mu,a1=aS, a2=aV, a3=aD, warm_start=warm_start),
            dtype=float
        )

    if len(x) == 2:
        sigma, omega = x
        x = np.array([1.0, 1.0, sigma, omega])


    l, lbar, sigma, omega = x

    y = [complex(v) for v in nl.roots(l, lbar)]

    return dict(
        sigma=sigma,
        omega=omega,
        l=l,
        lbar=lbar,
        fugacities=y,
        Lambda=nl.Lamba_CutOff,
        Gs=nl.Gs,
        m0=nl.m0,
        T=T,
        mu=mu,
        Gd=nl.Gd,
        a_S=aS,
        a_V=aV,
        a_D=aD,
    ), x






def main():
    # Parameters
    aS, aV, aD = 2, 2, 2
    gv, gd, T0 = 1e-4, 1.5, 270.0
    polyakov, device = False, "cuda"
    N_p, N_k = 1584, 264
    T, mu = 2.0, 0.0

    # Spatial momenta P (MeV)
    P_values = np.linspace(0.0, 2*np.pi*T, 30)
    P_array = torch.tensor(P_values, device=device, dtype=torch.float64)

    # Energy grid
    z_grid = torch.arange(-10000.0, 10000.0 + 1.9, 1.9,
                          device=device, dtype=torch.float64)

    # Solve thermodynamic state
    calc_args, x = solve_point(
        T=T, mu=mu, aS=aS, aV=aV, aD=aD,
        gv=gv, gd=gd, T0=T0, polyakov=polyakov
    )
    calc_args = calc_args.copy()
    calc_args.update(device=device, N_p=N_p, N_k=N_k)

    # Initialize calculators
    calculators = {
        "Scheme II": TorchPionCalculator_SchemeII(**calc_args),
        "Previous Version": TorchPionCalculator(**calc_args),
    }

    ratios, pion_masses_0 = {}, {}
    z = z_grid.cpu().numpy()
    search_mask = (z >= 0.0) & (z <= 1000.0)
    z_search = z[search_mask]

    for name, calc in calculators.items():
        # Calculate ImPi and RePi
        with torch.no_grad():
            im_pi = calc.im_pi(z_grid, P_array)
            re_pi = calc.re_pi_kk(z_grid, im_pi).cpu().numpy()

        # Find positive-energy roots:
        # RePi(z,P) = 1/(2 Gs)
        target = 1.0 / (2.0 * calc.Gs)
        masses = np.full(len(P_values), np.nan)

        for i in range(len(P_values)):
            f = target - re_pi[i, search_mask]
            crossings = np.where(f[:-1] * f[1:] < 0.0)[0]

            if len(crossings):
                j = crossings[0]
                masses[i] = z_search[j] - f[j] * (
                    z_search[j + 1] - z_search[j]
                ) / (f[j + 1] - f[j])

        print(f"\n{name}: T={T} MeV, mu={mu} MeV")
        print("       P [MeV]       m_pi(P) [MeV]")
        for P, mass in zip(P_values, masses):
            print(f"{P:14.4f} {mass:20.6f}")

        valid = np.isfinite(masses)
        if not valid[0]:
            print(f"No pole found at P=0 for {name}.")
            ratios[name] = np.full(len(P_values), np.nan)
            continue

        m_pi_0 = masses[0]
        pion_masses_0[name] = m_pi_0

        m2_calc = masses**2
        m2_rel = P_values**2 + m_pi_0**2
        ratio = np.full(len(P_values), np.nan)
        ratio[valid] = m2_calc[valid] / m2_rel[valid]
        ratios[name] = ratio

        print(f"\nm_pi(0) = {m_pi_0:.6f} MeV")
        print("       P [MeV]          Ratio")
        for P, r in zip(P_values, ratio):
            print(f"{P:14.4f} {r:16.8f}")

    # Dimensionless momentum
    q_over_T = P_values / T

    # Plot: Compare dispersion ratios
    fig, ax = plt.subplots(figsize=(8, 6))
    styles = {"Scheme II": "o-", "Previous Version": "s-"}

    for name, ratio in ratios.items():
        valid = np.isfinite(ratio)
        ax.plot(q_over_T[valid], ratio[valid], styles[name],
                markersize=5, label=name)

    ax.axhline(1.0, color="black", linestyle="--",
               label="Relativistic prediction")
    ax.set_xlabel(r"$P/T$")
    ax.set_ylabel(r"$m_\pi^2(P)/[P^2+m_\pi^2(0)]$")

    m_ii = pion_masses_0.get("Scheme II", np.nan)
    m_std = pion_masses_0.get("Previous Version", np.nan)
    ax.set_title(
        rf"Pion dispersion at $T={T}$ MeV"
        "\n"
        rf"$m_\pi^{{\mathrm{{Scheme\,II}}}}(0)={m_ii:.2f}$ MeV, "
        rf"$m_\pi^{{\mathrm{{Previous Version}}}}(0)={m_std:.2f}$ MeV"
    )

    ax.set_xlim(0, 2*np.pi)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
