"""
Locate the chiral critical end point (CEP) from saved gap-equation data.

Reads the gap CSVs written by MeanField_Potential.py,
    Mean-Field Gap Equations/<model>/GapEquations_state<s>_Gv<gv>.csv
(columns T, mu, sigma, omega, l, lbar; T and mu in MeV). With --Tscan or
--muscan it first solves missing points (via MeanField_Potential, in parallel
via mf_parallel.py) and appends them to that same CSV. Run from this folder:

    python MF-PhaseDiag.py --model PNJL --state 5 --gv 1e-6
    python MF-PhaseDiag.py --file "Mean-Field Gap Equations/NJL/GapEquations_state5_Gv1.csv"
    python MF-PhaseDiag.py --model PNJL --state 5 --gv 1e-6 --muscan --Tmin 1 --Tmax 300 --nmu 120 --mu-max 600 --slider
    python MF-PhaseDiag.py --overview --no-plot

Default method: the data are scanned at fixed T. For every T slice, sigma(mu)
is sorted in mu and the steepest step is located. That step is classified as
  - first order : an isolated discontinuity (much steeper than its neighbours)
  - crossover   : a smooth, resolved rise
The CEP lies between the last first-order T and the first crossover T. Inside
that bracket it is refined with the mean-field scaling of the jump,
(delta sigma)^2 ~ (T_CEP - T), extrapolated to zero.

--muscan: for every integer T in [--Tmin, --Tmax], mu = --mu-min (default 0)
and --nmu more values up to --mu-max are solved (warm-started along mu) and
appended to the gap CSV; then the fixed-T analysis above runs on exactly
those integer-T slices, plus (PNJL) the transition chemical potentials of
sigma, l and lbar from the peak of the slope.

--Tscan: the data are scanned at fixed mu instead. The mu values are those
present at the lowest T in the file; for each of them --nT new temperatures
(default 10, from the lowest T up to --Tmax) are solved with the gap
equation, warm-started from the previous T, and appended to the same gap
CSV (points already in the file are reused). Then sigma(T) at every fixed mu
is analysed the same way: the steepest step in T gives T_c(mu), first order
if it is an isolated jump. The CEP lies between the last crossover mu and the
first first-order mu, refined with (delta sigma)^2 ~ (mu - mu_CEP).

--overview: no solving. For NJL and PNJL x Gv/Gs in (1, 1e-6) and states
2, 3, 5, 6 (hard-coded), the chiral line is taken as the ridge of
|grad sigma| on T = 1..300 MeV, mu <= 500 MeV (needs a --muscan grid in the
files). Writes Mean-Field Gap Equations/TransitionLines_overview.png and
Mean-Field Gap Equations/PhaseDiagram/<model>_Gv<gv>.csv (wide format for
pgfplots: muC<s>, TC<s>, muF<s>, TF<s>, muCEP<s>, TCEP<s>).
"""

import argparse
import glob
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "Mean-Field Gap Equations")
NAME = re.compile(r"^GapEquations_state([-+\d.eE]+)_Gv([-+\d.eE]+)\.csv$")


def find_csv(model, state, gv):
    """Find the gap CSV for (model, state, Gv/Gs) whatever the number format."""
    folder = os.path.join(ROOT, model)
    for path in sorted(glob.glob(os.path.join(folder, "GapEquations_state*_Gv*.csv"))):
        match = NAME.match(os.path.basename(path))
        if not match:
            continue
        try:
            same = (
                abs(float(match.group(1)) - state) < 1e-9
                and abs(float(match.group(2)) - gv) < 1e-9
            )
        except ValueError:
            continue
        if same:
            return path
    raise FileNotFoundError(
        f"No gap CSV for state={state}, Gv={gv} in '{folder}'. Use --file."
    )


def load_gap_data(path):
    """Return arrays T, mu, sigma with bad rows and duplicate points removed."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    data = np.atleast_1d(data)
    T = np.round(data["T"], 8)
    mu = np.round(data["mu"], 8)
    sigma = data["sigma"]

    ok = np.isfinite(T) & np.isfinite(mu) & np.isfinite(sigma)
    T, mu, sigma = T[ok], mu[ok], sigma[ok]

    _, first = np.unique(np.column_stack([T, mu]), axis=0, return_index=True)
    first.sort()
    return T[first], mu[first], sigma[first]


def analyse_slice(mu, sigma, ratio, min_jump):
    """Analyse sigma(mu) at one fixed T. mu must be sorted, len >= 4."""
    slope = np.abs(np.diff(sigma) / np.diff(mu))
    i = int(np.argmax(slope))
    mid = 0.5 * (mu[i] + mu[i + 1])

    # Extrapolate each side linearly to the middle of the steepest step, so
    # the smooth part of the slope is not counted as part of the jump.
    left = sigma[i]
    if i >= 1:
        left += (sigma[i] - sigma[i - 1]) / (mu[i] - mu[i - 1]) * (mid - mu[i])
    right = sigma[i + 1]
    if i + 2 < len(mu):
        right -= (
            (sigma[i + 2] - sigma[i + 1]) / (mu[i + 2] - mu[i + 1]) * (mu[i + 1] - mid)
        )
    jump = abs(right - left)

    neighbours = [slope[j] for j in (i - 1, i + 1) if 0 <= j < len(slope)]
    isolated = slope[i] > ratio * max(neighbours)
    at_edge = i == 0 or i == len(slope) - 1

    return {
        "mu_c": mid,
        "jump": jump,
        "chi": slope[i],
        "slope": (sigma[i + 1] - sigma[i]) / (mu[i + 1] - mu[i]),
        "sigma_c": 0.5 * (sigma[i] + sigma[i + 1]),
        "first_order": bool(isolated and jump > min_jump and not at_edge),
        "at_edge": at_edge,
    }


def scan_fixed_T(T, mu, sigma, ratio, min_jump, min_points, T_values=None):
    rows, skipped = [], []
    for t in (np.unique(T) if T_values is None else T_values):
        sel = T == t
        if sel.sum() < min_points:
            skipped.append((float(t), int(sel.sum())))
            continue
        order = np.argsort(mu[sel])
        row = analyse_slice(mu[sel][order], sigma[sel][order], ratio, min_jump)
        row["T"] = float(t)
        rows.append(row)
    return rows, skipped


def locate_cep(rows, nfit):
    """Bracket the CEP and refine it. Returns a dict, or None with a reason."""
    first_order = [r for r in rows if r["first_order"]]
    if not first_order:
        return None, "no first-order slice found (crossover everywhere, or mu grid too coarse)"

    T_lo = max(r["T"] for r in first_order)
    above = [r for r in rows if r["T"] > T_lo and not r["at_edge"]]
    if not above:
        return None, f"still first order at the highest T in the data (T = {T_lo:g})"
    hi = min(above, key=lambda r: r["T"])
    T_hi = hi["T"]

    # (delta sigma)^2 is linear in T close to the CEP in mean field.
    fit = sorted(first_order, key=lambda r: r["T"])[-nfit:]
    T_cep, method = 0.5 * (T_lo + T_hi), "midpoint of bracket"
    if len(fit) >= 2:
        b, a = np.polyfit([r["T"] for r in fit], [r["jump"] ** 2 for r in fit], 1)
        if b < 0 and T_lo <= -a / b <= T_hi:
            T_cep, method = -a / b, f"jump^2 fit on {len(fit)} slices"

    mu_lo = max(first_order, key=lambda r: r["T"])["mu_c"]
    mu_cep = float(np.interp(T_cep, [T_lo, T_hi], [mu_lo, hi["mu_c"]]))

    return {
        "T": T_cep,
        "mu": mu_cep,
        "T_bracket": (T_lo, T_hi),
        "mu_bracket": tuple(sorted((mu_lo, hi["mu_c"]))),
        "method": method,
    }, None


_SCAN_CACHE = {}


def _solve_line(task):
    """Worker: solve the (T, mu) points of one scan line in order, each
    warm-started from the previous solution (see add_T_points/add_mu_points)."""
    import MeanField_Potential as MF

    label, points, warm, gv, gd, aS, polyakov, path = task
    new_here, fails = 0, []
    for t, m in points:
        try:
            _, warm, status = MF.get_gap_solution(
                t, m, gv, gd, aS, aS, aS, polyakov, _SCAN_CACHE, path, warm
            )
            new_here += status == "NEW"
        except Exception as e:  # keep going with the next point
            fails.append(((t, m), str(e)))
    return label, new_here, fails


def _warm_from_row(row, polyakov):
    if row is None:
        return None
    try:
        return np.array([float(row["l"]) if polyakov else 1.0,
                         float(row["lbar"]) if polyakov else 1.0,
                         float(row["sigma"]), float(row["omega"])])
    except (KeyError, ValueError, TypeError):
        return None


def _run_lines(cache, tasks, jobs, what):
    """Solve scan lines in parallel; the CSV is written by this process."""
    global _SCAN_CACHE
    _SCAN_CACHE = cache          # read by the workers (inherited on fork)

    from mf_parallel import default_jobs, run_parallel
    jobs = default_jobs() if jobs is None else jobs
    if tasks:
        print(f"Solving {len(tasks)} {what} lines on "
              f"{min(max(jobs, 1), len(tasks))} process(es)", flush=True)

    n_new = n_fail = 0
    for k, ((label, new_here, fails), rows) in enumerate(
            run_parallel(_solve_line, tasks, jobs)):
        for _, row, _ in rows:   # keep the main-process cache up to date
            cache[(round(float(row["T"]), 8), round(float(row["mu"]), 8))] = {
                key: str(v) for key, v in row.items()}
        n_new += new_here
        n_fail += len(fails)
        for (t, m), err in fails:
            print(f"  T = {t:g}, mu = {m:g}: gap solve failed ({err})", flush=True)
        print(f"  [{k + 1}/{len(tasks)}] {label}: {new_here} new", flush=True)
    return n_new, n_fail


def add_T_points(path, model, state, gv, gd, T, mu, nT, Tmax,
                 mu_min=None, mu_max=None, jobs=None, accuracy=0):
    """For every mu at the lowest T in the data, solve the gap equation at
    nT temperatures from the lowest T to Tmax (lowest T excluded) and append
    them to the gap CSV. Each mu line is followed upward in T, the previous
    solution being the warm start. Independent mu lines run on `jobs` CPU
    processes (default: all cores but two; the CSV is written only by this
    process). Returns the number of new points."""
    import MeanField_Potential as MF

    cache = MF.load_csv(path)
    T_low = float(T.min())
    mus = np.unique(mu[T == T_low])
    if mu_min is not None:
        mus = mus[mus >= mu_min]
    if mu_max is not None:
        mus = mus[mus <= mu_max]
    # same rounding as MF.make_T_grid (--Taccuracy decimals, 0 = integers)
    T_new = MF.make_T_grid(T_low, Tmax, nT + 1, accuracy)[1:]
    T_new = np.unique(T_new[T_new > T_low])
    polyakov = model == "PNJL"
    aS = int(round(state))

    todo = sum((round(float(t), 8), round(float(m), 8)) not in cache
               for m in mus for t in T_new)
    print(f"T scan: {len(mus)} mu values at T = {T_low:g}, "
          f"{len(T_new)} temperatures each up to T = {Tmax:g} "
          f"({todo} new gap solutions to compute)", flush=True)

    tasks = []
    for m in mus:
        m = float(m)
        warm = _warm_from_row(cache.get((round(T_low, 8), round(m, 8))), polyakov)
        if any((round(float(t), 8), round(m, 8)) not in cache for t in T_new):
            tasks.append((f"mu = {m:.6g}", [(float(t), m) for t in T_new], warm,
                          gv, gd, aS, polyakov, path))

    n_new, n_fail = _run_lines(cache, tasks, jobs, "mu")

    print(f"T scan done: {n_new} new points, {n_fail} failed.\n", flush=True)
    return n_new


def add_mu_points(path, model, state, gv, gd, T, mu, nmu, Tmin, Tmax,
                  mu_lo, mu_hi, jobs=None, accuracy=0):
    """For every integer T in [Tmin, Tmax], solve the gap equation at
    mu_lo and nmu more chemical potentials up to mu_hi (rounded to
    `accuracy` decimals as in MF.make_T_grid) and append them to the gap
    CSV. Each T line is followed upward in mu, the previous solution being
    the warm start; T lines run in parallel. Returns the scanned T values."""
    import MeanField_Potential as MF

    cache = MF.load_csv(path)
    Ts = np.arange(np.ceil(Tmin), np.floor(Tmax) + 1.0)
    mu_new = np.unique(MF.make_T_grid(mu_lo, mu_hi, nmu + 1, accuracy))
    polyakov = model == "PNJL"
    aS = int(round(state))

    todo = sum((round(float(t), 8), round(float(m), 8)) not in cache
               for t in Ts for m in mu_new)
    print(f"mu scan: {len(Ts)} integer temperatures from {Ts[0]:g} to {Ts[-1]:g}, "
          f"{len(mu_new)} chemical potentials each from {mu_new[0]:g} to "
          f"{mu_new[-1]:g} ({todo} new gap solutions to compute)", flush=True)

    tasks = []
    for t in Ts:
        t = float(t)
        if all((round(t, 8), round(float(m), 8)) in cache for m in mu_new):
            continue
        warm = _warm_from_row(cache.get((round(t, 8), round(float(mu_new[0]), 8))),
                              polyakov)
        tasks.append((f"T = {t:g}", [(t, float(m)) for m in mu_new], warm,
                      gv, gd, aS, polyakov, path))

    n_new, n_fail = _run_lines(cache, tasks, jobs, "T")
    print(f"mu scan done: {n_new} new points, {n_fail} failed.\n", flush=True)
    return Ts


def scan_fixed_mu(T, mu, sigma, ratio, min_jump, min_points, mu_values=None):
    """Analyse sigma(T) at every fixed mu with at least min_points T values.
    Rows use the same keys as scan_fixed_T, with T = T_c(mu) and mu_c = mu,
    so they can be plotted the same way; slope/chi are d sigma / dT."""
    rows, n_skipped = [], 0
    for m in (np.unique(mu) if mu_values is None else mu_values):
        sel = mu == m
        if sel.sum() < min_points:
            n_skipped += 1
            continue
        order = np.argsort(T[sel])
        row = analyse_slice(T[sel][order], sigma[sel][order], ratio, min_jump)
        row["T"] = row.pop("mu_c")
        row["mu_c"] = float(m)
        rows.append(row)
    return rows, n_skipped


def locate_cep_fixed_mu(rows, nfit):
    """CEP from fixed-mu slices: crossover at small mu, first order above."""
    first_order = [r for r in rows if r["first_order"]]
    if not first_order:
        return None, "no first-order slice found (crossover everywhere, or T grid too coarse)"

    mu_hi = min(r["mu_c"] for r in first_order)
    below = [r for r in rows if r["mu_c"] < mu_hi and not r["at_edge"]]
    if not below:
        return None, f"already first order at the lowest mu with a transition (mu = {mu_hi:g})"
    lo = max(below, key=lambda r: r["mu_c"])
    mu_lo = lo["mu_c"]

    # (delta sigma)^2 is linear in mu close to the CEP in mean field.
    fit = sorted(first_order, key=lambda r: r["mu_c"])[:nfit]
    mu_cep, method = 0.5 * (mu_lo + mu_hi), "midpoint of bracket"
    if len(fit) >= 2:
        b, a = np.polyfit([r["mu_c"] for r in fit], [r["jump"] ** 2 for r in fit], 1)
        if b > 0 and mu_lo <= -a / b <= mu_hi:
            mu_cep, method = -a / b, f"jump^2 fit on {len(fit)} slices"

    T_hi = min(first_order, key=lambda r: r["mu_c"])["T"]
    T_cep = float(np.interp(mu_cep, [mu_lo, mu_hi], [lo["T"], T_hi]))

    return {
        "T": T_cep,
        "mu": mu_cep,
        "T_bracket": tuple(sorted((lo["T"], T_hi))),
        "mu_bracket": (mu_lo, mu_hi),
        "method": method,
    }, None


def peak_T(Ts, y, sign=1.0):
    """Position of the steepest change of y along the scan variable, between
    grid points.

    slope_j = sign * dy/dx on each interval (midpoints t_j). Around the
    largest slope a parabola through the three slopes (j-1, j, j+1) is
    fitted; its vertex is the peak, kept inside [t_{j-1}, t_{j+1}]. At the
    ends of the range, or if the parabola does not open downward, the
    midpoint of the steepest interval is returned. sign = -1 for a
    decreasing quantity (sigma), +1 for an increasing one (l, lbar).
    """
    slope = sign * np.diff(y) / np.diff(Ts)
    tm = 0.5 * (Ts[1:] + Ts[:-1])
    i = int(np.argmax(slope))
    if 0 < i < len(slope) - 1:
        c2, c1, _ = np.polyfit(tm[i - 1:i + 2], slope[i - 1:i + 2], 2)
        if c2 < 0:
            return float(np.clip(-c1 / (2 * c2), tm[i - 1], tm[i + 1]))
    return float(tm[i])


# Scan geometry. "T": slices at fixed mu, sigma(T) (Tscan; rows from
# scan_fixed_mu with T = T_c). "mu": slices at fixed T, sigma(mu) (muscan and
# the default analysis; rows from scan_fixed_T with mu_c = mu_c).
_AXES = {
    "T": dict(fixed="mu_c", crit="T", fname=r"\mu", xname="T", fixed_var="mu"),
    "mu": dict(fixed="T", crit="mu_c", fname="T", xname=r"\mu", fixed_var="T"),
}


def _slice(T, mu, sigma, loops, fixed_value, x):
    """Sorted scan variable, sigma, l, lbar along one slice."""
    if x == "T":
        sel = mu == fixed_value
        xs = T[sel]
        keys = [(round(float(t), 8), round(float(fixed_value), 8)) for t in xs]
    else:
        sel = T == fixed_value
        xs = mu[sel]
        keys = [(round(float(fixed_value), 8), round(float(m), 8)) for m in xs]
    order = np.argsort(xs)
    xs, ss = xs[order], sigma[sel][order]
    keys = [keys[i] for i in order]
    lp = np.array([loops.get(k, (np.nan, np.nan)) for k in keys]) if loops \
        else np.full((len(xs), 2), np.nan)
    return xs, ss, lp.reshape(-1, 2)


def _has_loops(loops):
    return bool(loops) and any(abs(v[0] - 1.0) > 1e-12 or abs(v[1] - 1.0) > 1e-12
                               for v in loops.values())   # NJL stores l = lbar = 1


def polyakov_transitions(path, T, mu, sigma, rows, x="T"):
    """Chiral and deconfinement transitions per slice, all with the same
    method (peak_T along the scan variable x): c_sigma (steepest drop of
    sigma), c_l and c_lbar (steepest rise of l, lbar). For x = "T" these
    are temperatures at fixed mu, for x = "mu" chemical potentials at
    fixed T. Returns [] for NJL files."""
    loops = load_polyakov(path)
    if not _has_loops(loops):
        return []
    ax = _AXES[x]
    out = []
    for r in rows:
        f = r[ax["fixed"]]
        xs, ss, lp = _slice(T, mu, sigma, loops, f, x)
        ok = np.all(np.isfinite(lp), axis=1)
        xs, ss, lp = xs[ok], ss[ok], lp[ok]
        if len(xs) < 3:
            continue
        out.append({
            "fixed": float(f),
            "c_sigma": peak_T(xs, ss, -1.0),
            "c_l": peak_T(xs, lp[:, 0], 1.0),
            "c_lbar": peak_T(xs, lp[:, 1], 1.0),
            "first_order": r["first_order"],
            "at_edge": r["at_edge"],
            "d_grid": float(np.median(np.diff(xs))),
        })
    return out


def print_transitions(trans, x="T"):
    if not trans:
        return
    n = "T_c" if x == "T" else "mu_c"
    f = "mu" if x == "T" else "T"
    print(f"\nTransition {'temperatures' if x == 'T' else 'chemical potentials'}, "
          "all from the peak of the slope (parabola through the steepest "
          "interval and its neighbours)")
    print(f"{f:>10} {n + '(sigma)':>12} {n + '(l)':>10} {n + '(lbar)':>11} "
          f"{'l-sigma':>9} {'lbar-sigma':>11}")
    for t in trans:
        if t["at_edge"]:
            continue
        print(f"{t['fixed']:10.5g} {t['c_sigma']:12.5g} {t['c_l']:10.5g} "
              f"{t['c_lbar']:11.5g} {t['c_l'] - t['c_sigma']:9.3g} "
              f"{t['c_lbar'] - t['c_sigma']:11.3g}")


# -------------------------------------------------------------------------
# --muscan: transition lines as ridges of |grad y| in the (mu, T) plane
# -------------------------------------------------------------------------
# Definition: the transition is where y (sigma, l or lbar) changes fastest,
# measured along its own gradient. With g2 = |grad y|^2 that is the curve
#     R = grad y . grad g2 = 0     (g2 maximal along the gradient direction),
# which is independent of how the (mu, T) plane is sliced and gives one
# continuous line through crossover, CEP and first-order region.
#
# Steps (ridge_lines):
#   1. every scanned T row is interpolated onto a 1-MeV mu grid using ALL
#      its points (the 5-MeV scan plus the 0.25-MeV first-order refinement),
#   2. light Gaussian smoothing (default 2 MeV in T, 4 MeV in mu) so second
#      derivatives are not grid noise,
#   3. the zero contour of R (contourpy) where |grad y| is not negligible,
#   4. pieces are kept if they are long enough and are maxima of g2
#      (directional derivative of R along grad y negative on most of them).

RIDGE_SMOOTH = (2.0, 4.0)     # Gaussian width in MeV: (T, mu)
RIDGE_DMU = 1.0               # mu resolution of the interpolated grid (MeV)


def fine_grid(T, mu, y, T_lines, mu_max, dmu=RIDGE_DMU):
    """y on (T_lines x [0, mu_max] every dmu MeV); each T row is linearly
    interpolated from all points of that row. Rows with < 10 points: NaN."""
    ml = np.arange(0.0, mu_max + 1e-9, dmu)
    Y = np.full((len(T_lines), len(ml)), np.nan)
    for i, t in enumerate(T_lines):
        sel = T == t
        if sel.sum() < 10:
            continue
        m, v = mu[sel], y[sel]
        o = np.argsort(m)
        m, v = m[o], v[o]
        keep = np.isfinite(v)
        Y[i] = np.interp(ml, m[keep], v[keep], left=np.nan, right=np.nan)
    return np.asarray(T_lines, float), ml, Y


def ridge_lines(T, mu, y, T_lines, mu_max, smooth=RIDGE_SMOOTH,
                min_len=30.0, g_floor=1e-6, max_frac=0.6, flat_only=False):
    """Transition line(s) of y as polylines (N x 2 arrays: mu, T), longest
    first. See the block comment above. flat_only: split the lines where
    they turn steeper than 45 degrees and keep the flat stretches (used for
    l, lbar: keeps the deconfinement line, drops the small induced step of
    the Polyakov loop along the steep chiral first-order line)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    import contourpy

    Tl, ml, Y = fine_grid(T, mu, y, T_lines, mu_max)
    rows = np.all(np.isfinite(Y), axis=1)
    if rows.sum() < 5:
        return []
    Tl, Y = Tl[rows], Y[rows]
    dT = np.median(np.diff(Tl))
    Ys = gaussian_filter(Y, (smooth[0] / dT, smooth[1] / RIDGE_DMU), mode="nearest")

    gT, gm = np.gradient(Ys, Tl, ml)
    g2 = gT ** 2 + gm ** 2
    aT, am = np.gradient(g2, Tl, ml)
    R = gT * aT + gm * am                 # derivative of g2 along grad y
    bT, bm = np.gradient(R, Tl, ml)
    D = gT * bT + gm * bm                 # < 0 where g2 has a maximum

    Rm = np.where(g2 > g_floor * np.nanmax(g2), R, np.nan)
    out = []
    for L in contourpy.contour_generator(ml, Tl, Rm).lines(0.0):
        if len(L) < 3:
            continue
        if np.sum(np.hypot(*np.diff(L, axis=0).T)) < min_len:
            continue
        fi = np.interp(L[:, 1], Tl, np.arange(len(Tl)))
        fj = np.interp(L[:, 0], ml, np.arange(len(ml)))
        if np.mean(map_coordinates(D, [fi, fj], order=1) < 0) < max_frac:
            continue
        pieces = [L]
        if flat_only:
            seg = np.diff(L, axis=0)
            w = 5                          # direction averaged over ~5 MeV
            sm_T = np.convolve(seg[:, 1], np.ones(w) / w, "same")
            sm_m = np.convolve(seg[:, 0], np.ones(w) / w, "same")
            flat = np.abs(sm_T) <= np.abs(sm_m)
            pieces, start = [], None
            for k, f in enumerate(np.append(flat, False)):
                if f and start is None:
                    start = k
                elif not f and start is not None:
                    pieces.append(L[start:k + 1])
                    start = None
        for P in pieces:
            if len(P) < 3 or np.sum(np.hypot(*np.diff(P, axis=0).T)) < min_len:
                continue
            if P[0, 1] < P[-1, 1]:        # orient from high to low T
                P = P[::-1]
            out.append(P)
    out.sort(key=lambda L: -np.sum(np.hypot(*np.diff(L, axis=0).T)))
    return out


def _mu_max(mu, T_lines, T):
    return float(np.max(mu[np.isin(T, T_lines)]))


def kind_of(row, var="mu"):
    if row["at_edge"]:
        return f"no transition inside {var} range"
    return "first order" if row["first_order"] else "crossover"


def load_polyakov(path):
    """(T, mu) -> (l, lbar) from the gap CSV, or {} if there are no such columns."""
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if "l" not in data.dtype.names or "lbar" not in data.dtype.names:
        return {}
    out = {}
    for t, m, l, lb in zip(data["T"], data["mu"], data["l"], data["lbar"]):
        if np.isfinite(t) and np.isfinite(m) and np.isfinite(l) and np.isfinite(lb):
            out.setdefault((round(float(t), 8), round(float(m), 8)), (float(l), float(lb)))
    return out


def make_slider(path, T, mu, sigma, rows, x="T"):
    """Order parameters along the scan variable with a slider over slices.

    x = "T": sigma, l, lbar vs T, slider over mu (rows from scan_fixed_mu).
    x = "mu": sigma, l, lbar vs mu, slider over T (rows from scan_fixed_T).
    Left axis: sigma with the transition line (dashed red) and the tangent
    there. Right axis (PNJL files): Polyakov loops l and lbar.
    """
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    ax_info = _AXES[x]
    loops = load_polyakov(path)
    show_loops = _has_loops(loops)

    slices = [_slice(T, mu, sigma, loops if show_loops else {}, r[ax_info["fixed"]], x)
              for r in rows]
    X_all = np.concatenate([sl[0] for sl in slices])
    s_all = np.concatenate([sl[1] for sl in slices])

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.subplots_adjust(bottom=0.2, right=0.86 if show_loops else 0.95)
    (curve,) = ax.plot([], [], "o-", ms=3, color="C0", label=r"$\sigma$")
    crit_label = r"$T_c$" if x == "T" else r"$\mu_c$"
    vline = ax.axvline(0.0, color="r", ls="--", label=crit_label)
    (tangent,) = ax.plot([], [], "k-", lw=1.2)
    half = 0.08 * (X_all.max() - X_all.min())
    pad = 0.05 * (s_all.max() - s_all.min() or 1.0)
    ax.set_xlim(X_all.min(), X_all.max())
    ax.set_ylim(s_all.min() - pad, s_all.max() + pad)
    ax.set_xlabel(r"$T$ [MeV]" if x == "T" else r"$\mu$ [MeV]")
    ax.set_ylabel(r"$\sigma$ [MeV]", color="C0")
    ax.grid(alpha=0.3)
    handles = [curve, vline]

    if show_loops:
        ax2 = ax.twinx()
        (l_curve,) = ax2.plot([], [], "s-", ms=3, color="C2", label=r"$\ell$")
        (lb_curve,) = ax2.plot([], [], "^--", ms=3, color="C1", label=r"$\bar\ell$")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_ylabel(r"$\ell,\ \bar\ell$")
        handles += [l_curve, lb_curve]
    ax.legend(handles=handles, loc="center right", fontsize=9)

    slider = Slider(fig.add_axes([0.15, 0.05, 0.65, 0.03]),
                    rf"${ax_info['fname']}$", 0, len(rows) - 1, valinit=0, valstep=1)
    fixed_name = r"$\mu$" if x == "T" else "$T$"
    dname = r"d\sigma/dT" if x == "T" else r"d\sigma/d\mu"

    def update(_=None):
        i = int(slider.val)
        r = rows[i]
        xs, ss, lp = slices[i]
        c = r[ax_info["crit"]]
        curve.set_data(xs, ss)
        if show_loops:
            l_curve.set_data(xs, lp[:, 0])
            lb_curve.set_data(xs, lp[:, 1])
        vline.set_xdata([c, c])
        vline.set_visible(not r["at_edge"])
        dx = np.array([-half, half])
        tangent.set_data(c + dx, r["sigma_c"] + r["slope"] * dx)
        tangent.set_visible(not r["at_edge"])
        title = (f"{fixed_name} = {r[ax_info['fixed']]:.6g} MeV   "
                 f"({kind_of(r, ax_info['xname'].strip(chr(92)))}, {len(xs)} points)")
        if not r["at_edge"]:
            title += f"\n{crit_label} = {c:.6g} MeV     ${dname}$ = {r['slope']:.4g}"
        ax.set_title(title)
        slider.valtext.set_text(f"{r[ax_info['fixed']]:.4g}")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update()
    return slider  # keep a reference, or the slider stops responding


def chiral_line(T, mu, sigma, T_lines, min_points=6, ratio=3.0, nfit=4):
    """Chiral transition of one gap file from the --muscan grid.
    Returns (line, cep): line = (N x 3) array mu, T, first_order (1/0),
    ordered from high to low T; cep = dict or None (locate_cep)."""
    keep = mu <= 500.0
    T, mu, sigma = T[keep], mu[keep], sigma[keep]
    rows, _ = scan_fixed_T(T, mu, sigma, ratio, 1e-3 * np.max(np.abs(sigma)),
                           min_points, T_values=T_lines)
    cep, _ = locate_cep(rows, nfit)
    lines = ridge_lines(T, mu, sigma, T_lines, _mu_max(mu, T_lines, T))
    if not lines:
        return np.empty((0, 3)), cep
    L = lines[0]
    fo = (L[:, 1] <= cep["T"]).astype(float) if cep else np.zeros(len(L))
    return np.column_stack([L, fo]), cep


def _thin(P, step=2.0):
    """Keep about one point per `step` MeV of arc length (ends kept)."""
    if len(P) < 3:
        return P
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    keep = np.unique(np.searchsorted(arc, np.arange(0.0, arc[-1], step)))
    keep = np.union1d(keep, [len(P) - 1])
    return P[keep]


def overview(models=("NJL", "PNJL"), gvs=(1.0, 1e-6), states=(2, 3, 5, 6),
             show=True, T_lines=np.arange(1.0, 301.0)):
    """All states of every (model, Gv) case: one panel per case, colour =
    state, solid = first order, dashed = crossover, star = CEP. Writes the
    figure (TransitionLines_overview.png, gap-equation folder) and per case
    PhaseDiagram/<model>_Gv<gv>.csv in "wide" form for LaTeX/pgfplots:
        muC<s>, TC<s>      crossover line of state s (ends at the CEP)
        muF<s>, TF<s>      first-order line (starts at the CEP)
        muCEP<s>, TCEP<s>  the CEP (first row)
    columns padded with nan, about one point per 2 MeV of line. The lowest-T
    point (T = 1 MeV) is repeated at T = 0 with the same mu so the line
    reaches the mu axis."""
    import matplotlib.pyplot as plt

    cases = [(m, g) for m in models for g in gvs]
    ncol = 2 if len(cases) > 1 else 1
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.5 * ncol, 5 * nrow), squeeze=False)
    colors = dict(zip(states, plt.rcParams["axes.prop_cycle"].by_key()["color"]))

    out_dir = os.path.join(ROOT, "PhaseDiagram")
    os.makedirs(out_dir, exist_ok=True)
    for ax, (model, gv) in zip(axes.flat, cases):
        cols = {}                                  # wide CSV columns
        print(f"\n{model}, Gv/Gs = {gv:g}")
        print(f"{'state':>6} {'CEP mu':>9} {'CEP T':>8} {'T_c(mu=0)':>10} {'mu_c(T=1)':>10}")
        for st in states:
            try:
                path = find_csv(model, st, gv)
            except FileNotFoundError as e:
                print(f"{st:>6}  {e}")
                continue
            T, mu, sigma = load_gap_data(path)
            line, cep = chiral_line(T, mu, sigma, T_lines)
            if not len(line):
                print(f"{st:>6}  no transition line found")
                continue
            c = colors[st]
            fo = line[:, 2] > 0.5
            co = ~fo
            if cep:   # share the CEP point so the two parts touch
                co |= np.isclose(line[:, 1], line[fo, 1].max()) if fo.any() else co
            lab = f"state {st}"
            if co.any():
                ax.plot(line[co, 0], line[co, 1], "--", color=c, lw=2, label=lab)
                lab = None
            if fo.any():
                ax.plot(line[fo, 0], line[fo, 1], "-", color=c, lw=2.5, label=lab)
            if cep:
                ax.plot(cep["mu"], cep["T"], "*", color=c, mec="k", ms=14)
            # wide CSV: crossover and first-order parts (both end at the CEP
            # so they join), thinned to about one point per 2 MeV of line
            pts_c, pts_f = line[co, :2], line[fo, :2]
            if cep:
                c_pt = np.array([[cep["mu"], cep["T"]]])
                pts_c = np.vstack([pts_c, c_pt]) if len(pts_c) else pts_c
                pts_f = np.vstack([c_pt, pts_f]) if len(pts_f) else pts_f
            pts_c = _thin(pts_c) if len(pts_c) else pts_c
            pts_f = _thin(pts_f) if len(pts_f) else pts_f
            # extend the low-T end to T = 0 at the same mu (lowest T is 1 MeV)
            if len(pts_f):
                pts_f = np.vstack([pts_f, [pts_f[-1, 0], 0.0]])
            elif len(pts_c):
                pts_c = np.vstack([pts_c, [pts_c[-1, 0], 0.0]])
            cols[f"muC{st}"], cols[f"TC{st}"] = pts_c.T if len(pts_c) else ([], [])
            cols[f"muF{st}"], cols[f"TF{st}"] = pts_f.T if len(pts_f) else ([], [])
            cols[f"muCEP{st}"] = [cep["mu"]] if cep else []
            cols[f"TCEP{st}"] = [cep["T"]] if cep else []
            Tc0 = line[np.argmin(line[:, 0]), 1]
            mu1 = line[np.argmin(line[:, 1]), 0]
            ce = f"{cep['mu']:9.2f} {cep['T']:8.2f}" if cep else f"{'none':>9} {'':>8}"
            print(f"{st:>6} {ce} {Tc0:10.2f} {mu1:10.2f}")

        out_csv = os.path.join(out_dir, f"{model}_Gv{gv:g}.csv")
        n = max((len(v) for v in cols.values()), default=0)
        names = list(cols)
        with open(out_csv, "w") as f:
            f.write(",".join(names) + "\n")
            for k in range(n):
                f.write(",".join(f"{cols[c][k]:.3f}" if k < len(cols[c]) else "nan"
                                 for c in names) + "\n")
        print(f"CSV: {out_csv}")

        ax.set_title(f"{model}, $G_v/G_s$ = {gv:g}")
        ax.set_xlabel(r"$\mu$ [MeV]")
        ax.set_ylabel(r"$T$ [MeV]")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        h, lab = ax.get_legend_handles_labels()
        from matplotlib.lines import Line2D
        h += [Line2D([], [], color="k", ls="--", lw=2, label="crossover"),
              Line2D([], [], color="k", ls="-", lw=2.5, label="first order"),
              Line2D([], [], color="w", marker="*", mec="k", mfc="0.6", ms=12, label="CEP")]
        ax.legend(handles=h, fontsize=8, loc="lower left")
    for ax in list(axes.flat)[len(cases):]:
        ax.axis("off")

    fig.suptitle("Chiral transition lines (ridge of $|\\nabla\\sigma|$, --muscan grid)")
    fig.tight_layout()
    png = os.path.join(ROOT, "TransitionLines_overview.png")
    fig.savefig(png, dpi=200)
    print(f"\nFigure: {png}")
    try:
        fig.canvas.manager.set_window_title("MF phase diagrams")
    except AttributeError:
        pass
    if show:
        plt.show()


def main():
    class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
        """Keep description/epilog layout; append defaults (except None/False)."""
        def _get_help_string(self, action):
            h = action.help or ""
            d = action.default
            if ("%(default)" not in h and d is not None and d is not False
                    and d is not argparse.SUPPRESS):
                h += " (default: %(default)s)"
            return h

    ap = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        description="""\
Locate the chiral critical end point (CEP) and transition line from the
mean-field gap CSVs (T, mu in MeV)
  Mean-Field Gap Equations/<model>/GapEquations_state<s>_Gv<gv>.csv
written by MeanField_Potential.py.

Modes:
  (default)   analyse existing data in fixed-T slices: steepest step of
              sigma(mu) -> mu_c(T), first order vs crossover, CEP bracket and
              (delta sigma)^2 fit. Nothing is solved or written.
  --muscan    first solve a regular grid: every integer T in [--Tmin, --Tmax],
              --nmu+1 mu values from --mu-min to --mu-max (appended to the gap
              CSV, existing points reused), then analyse those fixed-T slices
              (+ l, lbar transitions for PNJL).
  --Tscan     first solve --nT new T values (lowest T in the file .. --Tmax) for
              every mu present at the lowest T, then analyse fixed-mu slices
              sigma(T) -> T_c(mu) and the CEP.
  --overview  no solving: hard-coded comparison of states 2,3,5,6 for NJL/PNJL x
              Gv/Gs 1, 1e-6 (ridge of |grad sigma|, T = 1..300, mu <= 500).
              Writes Mean-Field Gap Equations/TransitionLines_overview.png and
              Mean-Field Gap Equations/PhaseDiagram/<model>_Gv<gv>.csv.
              All other options are ignored.

Solving uses T0 = 270 MeV (PNJL) and runs one scan line per CPU process.""",
        epilog="""\
examples:
  python MF-PhaseDiag.py --model PNJL --state 5 --gv 1e-6
  python MF-PhaseDiag.py --model NJL --state 5 --gv 1 --muscan --Tmin 1 --Tmax 300 \\
         --mu-max 600 --nmu 120 --jobs 8 --slider
  python MF-PhaseDiag.py --file "Mean-Field Gap Equations/PNJL/GapEquations_state5_Gv1e-06.csv" \\
         --Tscan --nT 200 --Tmax 200 --mu-min 0 --mu-max 400
  python MF-PhaseDiag.py --overview --no-plot""",
    )

    src = ap.add_argument_group("input data")
    src.add_argument("--model", default="NJL", choices=["NJL", "PNJL"],
                     help="model folder under 'Mean-Field Gap Equations/'")
    src.add_argument("--state", type=float, default=5,
                     help="parameter set / form factor (0, 2, 3, 4, 5, 6 as in "
                          "MeanField_Potential.variable_map); matched "
                          "numerically against the file name")
    src.add_argument("--gv", type=float, default=1, metavar="GV/GS",
                     help="Gv/Gs of the gap file (matched numerically, so 1e-6 "
                          "finds ..._Gv1e-06.csv)")
    src.add_argument("--file", metavar="CSV",
                     help="gap CSV to use instead of --model/--state/--gv. For "
                          "solving (--Tscan/--muscan) state and Gv/Gs are read "
                          "from the file name and the model from its folder")
    src.add_argument("--mu-min", type=float, metavar="MeV",
                     help="ignore points below this mu in the analysis; with "
                          "--muscan also the first solved mu (then default 0); "
                          "with --Tscan only mu lines >= this are solved")
    src.add_argument("--mu-max", type=float, metavar="MeV",
                     help="ignore points above this mu in the analysis; with "
                          "--muscan also the last solved mu (default: largest "
                          "mu in the file); with --Tscan only mu lines <= this "
                          "are solved")

    ana = ap.add_argument_group("transition analysis")
    ana.add_argument("--ratio", type=float, default=3.0,
                     help="the steepest step of a slice counts as a jump "
                          "(candidate first order) if its slope is more than "
                          "this factor above both neighbouring intervals")
    ana.add_argument("--min-jump", type=float, metavar="MeV",
                     help="smallest jump in sigma counted as first order "
                          "(default: 1e-3 of max |sigma| in the analysed data)")
    ana.add_argument("--min-points", type=int, default=6,
                     help="skip slices with fewer points than this along the "
                          "scan variable (mu per T, or T per mu with --Tscan); "
                          "values below 4 are raised to 4")
    ana.add_argument("--nfit", type=int, default=4,
                     help="number of first-order slices nearest the CEP used "
                          "in the linear (delta sigma)^2 fit")

    scan = ap.add_argument_group("mode / solving new points")
    scan.add_argument("--muscan", action="store_true",
                      help="solve sigma(mu) at every integer T in "
                           "[--Tmin, --Tmax]: mu = --mu-min and --nmu more "
                           "points up to --mu-max (saved to the gap CSV), then "
                           "analyse at fixed T. Not with --Tscan")
    scan.add_argument("--Tscan", action="store_true",
                      help="for every mu at the lowest T in the data solve "
                           "--nT new temperatures up to --Tmax (saved to the "
                           "gap CSV), then analyse sigma(T) at fixed mu. Not "
                           "with --muscan")
    scan.add_argument("--Tmin", type=float, metavar="MeV",
                      help="lowest T for --muscan (default: lowest T in the "
                           "data); rounded up to an integer")
    scan.add_argument("--Tmax", type=float, metavar="MeV",
                      help="highest T for --Tscan / --muscan (default: highest "
                           "T in the data)")
    scan.add_argument("--nmu", type=int, default=10,
                      help="--muscan: new chemical potentials per T after "
                           "--mu-min (grid of nmu+1 points, linspace)")
    scan.add_argument("--muaccuracy", type=int, choices=[0, 1, 2], default=0,
                      help="--muscan: decimals kept in the solved mu values "
                           "(0 = integer MeV; duplicates after rounding merged)")
    scan.add_argument("--nT", type=int, default=10,
                      help="--Tscan: new temperatures per mu line (lowest T "
                           "excluded, linspace up to --Tmax)")
    scan.add_argument("--Taccuracy", type=int, choices=[0, 1, 2], default=0,
                      help="--Tscan: decimals kept in the new temperatures, as "
                           "in MeanField_Potential.make_T_grid (0 = integer MeV)")
    scan.add_argument("--gd", type=float, default=1.0, metavar="GD/GS",
                      help="Gd/Gs passed to the gap solver for new points "
                           "(--Tscan/--muscan); does not affect the mean-field "
                           "solution")
    scan.add_argument("--jobs", type=int,
                      help="CPU processes for solving in --Tscan/--muscan, one "
                           "scan line each (default: all cores but two; "
                           "1 = serial)")
    scan.add_argument("--no-solve", action="store_true",
                      help="with --Tscan/--muscan: only analyse the existing "
                           "data, do not solve new points")
    scan.add_argument("--overview", action="store_true",
                      help="no solving: plot the chiral lines of states 2 3 5 6 "
                           "for NJL/PNJL x Gv/Gs 1, 1e-6 (one panel each, solid "
                           "= first order, dashed = crossover, star = CEP), "
                           "write PhaseDiagram/<model>_Gv<gv>.csv (wide format "
                           "for pgfplots) and the PNG, and open the window. "
                           "Ignores all other options except --no-plot")

    out = ap.add_argument_group("plots")
    out.add_argument("--slider", action="store_true",
                     help="interactive plot of sigma (and l, lbar for PNJL) "
                          "with the transition line and tangent: vs mu with a "
                          "slider over T for --muscan; vs T with a slider over "
                          "mu otherwise (needs slices with >= --min-points T "
                          "values, e.g. from --Tscan)")
    out.add_argument("--no-plot", action="store_true",
                     help="with --overview: write the CSVs and figure, do not "
                          "open the window (no effect otherwise)")
    args = ap.parse_args()
    if args.overview:
        overview(show=not args.no_plot)
        return
    if args.Tscan and args.muscan:
        ap.error("use either --Tscan or --muscan")

    path = args.file or find_csv(args.model, args.state, args.gv)
    T, mu, sigma = load_gap_data(path)

    def model_of_file():
        model, state, gv = args.model, args.state, args.gv
        if args.file:  # take model/state/Gv from the file itself
            match = NAME.match(os.path.basename(path))
            if not match:
                raise SystemExit("Cannot read state/Gv from the file name; "
                                 "use --model/--state/--gv instead of --file.")
            state, gv = float(match.group(1)), float(match.group(2))
            folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
            if folder in ("NJL", "PNJL"):
                model = folder
        return model, state, gv

    T_lines = None
    if args.muscan:
        Tmin = args.Tmin if args.Tmin is not None else float(T.min())
        Tmax = args.Tmax if args.Tmax is not None else float(T.max())
        mu_lo = args.mu_min if args.mu_min is not None else 0.0
        mu_hi = args.mu_max if args.mu_max is not None else float(mu.max())
        if np.floor(Tmax) < np.ceil(Tmin) or mu_hi <= mu_lo or args.nmu < 1:
            raise SystemExit("--muscan needs Tmin <= Tmax, mu-max > mu-min and --nmu >= 1.")
        T_lines = np.arange(np.ceil(Tmin), np.floor(Tmax) + 1.0)
        if not args.no_solve:
            model, state, gv = model_of_file()
            add_mu_points(path, model, state, gv, args.gd, T, mu, args.nmu,
                          Tmin, Tmax, mu_lo, mu_hi, args.jobs, args.muaccuracy)
            T, mu, sigma = load_gap_data(path)

    if args.Tscan and not args.no_solve:
        model, state, gv = args.model, args.state, args.gv
        if args.file:  # take model/state/Gv from the file itself
            match = NAME.match(os.path.basename(path))
            if not match:
                raise SystemExit("Cannot read state/Gv from the file name; "
                                 "use --model/--state/--gv instead of --file.")
            state, gv = float(match.group(1)), float(match.group(2))
            folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
            if folder in ("NJL", "PNJL"):
                model = folder
        Tmax = args.Tmax if args.Tmax is not None else float(T.max())
        if args.nT < 1 or Tmax <= T.min():
            raise SystemExit("--Tscan needs --nT >= 1 and --Tmax above the lowest T.")
        add_T_points(path, model, state, gv, args.gd, T, mu, args.nT, Tmax,
                     args.mu_min, args.mu_max, args.jobs, args.Taccuracy)
        T, mu, sigma = load_gap_data(path)

    keep = np.ones(len(T), dtype=bool)
    if args.mu_min is not None:
        keep &= mu >= args.mu_min
    if args.mu_max is not None:
        keep &= mu <= args.mu_max
    T, mu, sigma = T[keep], mu[keep], sigma[keep]
    if len(T) == 0:
        raise SystemExit("No data points left to analyse.")

    min_jump = args.min_jump
    if min_jump is None:
        min_jump = 1e-3 * np.max(np.abs(sigma))

    min_points = max(args.min_points, 4)

    if args.Tscan:
        # only the scanned lines: the mu values present at the lowest T
        # (other mu values have scattered T points from older scans)
        mu_lines = np.unique(mu[T == T.min()])
        rows, n_skipped = scan_fixed_mu(T, mu, sigma, args.ratio, min_jump, min_points,
                                        mu_values=mu_lines)
        print(f"File: {path}")
        print(f"{len(T)} points, {len(rows)} fixed-mu slices analysed "
              f"({n_skipped} mu values with fewer than {min_points} T points skipped)")
        print()
        if not rows:
            raise SystemExit("No mu slice has enough T points (see --min-points / --nT).")

        print(f"{'mu':>12} {'T_c':>12} {'jump':>12} {'max|ds/dT|':>12}  type")
        for r in rows:
            print(f"{r['mu_c']:12.6g} {r['T']:12.6g} {r['jump']:12.4e} "
                  f"{r['chi']:12.4e}  {kind_of(r, 'T')}")

        cep, reason = locate_cep_fixed_mu(rows, args.nfit)
        print()
        if cep is None:
            print(f"CEP not located: {reason}.")
        else:
            print("Chiral critical end point")
            print(f"  T_CEP  = {cep['T']:.6g}   (between {cep['T_bracket'][0]:g} and {cep['T_bracket'][1]:g})")
            print(f"  mu_CEP = {cep['mu']:.6g}   (between {cep['mu_bracket'][0]:g} and {cep['mu_bracket'][1]:g})")
            print(f"  refined by: {cep['method']}")

        trans = polyakov_transitions(path, T, mu, sigma, rows, x="T")
        print_transitions(trans, x="T")

        if args.slider:
            slider = make_slider(path, T, mu, sigma, rows, x="T")  # noqa: F841
            import matplotlib.pyplot as plt

            plt.show()
        return

    rows, skipped = scan_fixed_T(T, mu, sigma, args.ratio, min_jump, min_points,
                                 T_values=T_lines)

    print(f"File: {path}")
    print(f"{len(T)} points at {len(rows) + len(skipped)} distinct T values, "
          f"{len(rows)} T slices analysed")
    if skipped:
        print(f"Skipped {len(skipped)} T values with fewer than {min_points} mu points:")
        for t, n in skipped:
            print(f"  T = {t:g}: {n} point{'s' if n != 1 else ''}")
    print()
    if not rows:
        raise SystemExit("No T slice has enough mu points (see --min-points).")

    print(f"{'T':>12} {'mu_c':>12} {'jump':>12} {'max|ds/dmu|':>12}  type")
    for r in rows:
        print(f"{r['T']:12.6g} {r['mu_c']:12.6g} {r['jump']:12.4e} {r['chi']:12.4e}  {kind_of(r)}")

    cep, reason = locate_cep(rows, args.nfit)
    print()
    if cep is None:
        print(f"CEP not located: {reason}.")
    else:
        print("Chiral critical end point")
        print(f"  T_CEP  = {cep['T']:.6g}   (between {cep['T_bracket'][0]:g} and {cep['T_bracket'][1]:g})")
        print(f"  mu_CEP = {cep['mu']:.6g}   (between {cep['mu_bracket'][0]:g} and {cep['mu_bracket'][1]:g})")
        print(f"  refined by: {cep['method']}")

    if args.muscan:
        trans = polyakov_transitions(path, T, mu, sigma, rows, x="mu")
        print_transitions(trans, x="mu")

    if args.slider:
        if args.muscan:
            slider = make_slider(path, T, mu, sigma, rows, x="mu")  # noqa: F841
        else:
            rows_mu, _ = scan_fixed_mu(T, mu, sigma, args.ratio, min_jump, min_points)
            if rows_mu:
                slider = make_slider(path, T, mu, sigma, rows_mu, x="T")  # noqa: F841
            else:
                print(f"\n--slider: no mu value has {min_points} or more T points; "
                      "run with --Tscan first to add T points at fixed mu.")
    if args.slider:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()