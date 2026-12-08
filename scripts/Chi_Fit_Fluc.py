#!/usr/bin/env python3
"""
Susceptibilities chi_n(T) from the fluctuation-pressure CSVs written by
Fluc-Pressure.py: at every T, a weighted even polynomial in x = mu/T,
    P/T^4 = chi_0 + sum_{n=2,4,6,8} chi_n x^n / n!,
is fitted with the intercept fixed to the mu = 0 value (chi_0 = P/T^4 at
mu = 0; T without a mu = 0 point are skipped) and Gaussian weights
exp(-(x/w)^2) that favour small mu/T. The weight scale w starts at 0.3 and
can be changed live with a log slider (0.02 ... 5).

Input: Fluc Pressure/**/Pressure[WithLandau]_scheme<s>_state<n>_Gv<gv>_Gd<gd>.csv
(T, mu, P in MeV / MeV^4). With --summed/--versus also the mean-field quark
pressure MF_Thermodynamics/<NJL|PNJL>/Raw/Thermodynamics_state<n>_Gv<gv>_T0270.csv
(P - P_vac, P_vac = P at the lowest T and mu = 0).

Selection modes:
  (none)        walk down the folders below 'Fluc Pressure' (one menu per
                level, each with an "All" option), then pick ONE file
  --all         as above, then pick a (Landau, scheme, Gv, Gd) group and
                overlay every state in it
  --diquark / --pion / --sigma
                no folder menus: take every folder whose path contains a
                directory of that channel name (flags combine); pick one file,
                or with --all overlay every matching file (needs --gv)
  --summed meson|all
                quark mean field vs quark + pion + sigma (meson) or
                + diquark too (all); one curve pair per model / Landau /
                scheme / state that has all channels (needs --gv)
  --versus      quark + pion + sigma (dashed) vs quark + pion + sigma +
                diquark (solid), on the same (T, mu) points (needs --gv)
In the summed modes, channels on a different mu/T grid are interpolated
(PCHIP in T, then in mu/T), and T with fewer than 5 mu points are dropped.

Output: two interactive windows (chi_n vs T with order check boxes; fit at
one T with temperature and weight sliders, plus per-curve check boxes when
several curves are shown). The "Save chi0, chi2 CSV" button writes
    <common folder>/Susceptibilities/<tag>.csv
    (<common folder>/Susceptibilities (Summed)/<tag>.csv for --summed/--versus)
with columns T, <curve>P (chi_0) for every curve, then <curve>Chi (chi_2);
nan where a curve has no data at that T. <tag> is built from the shared
channel / Landau / scheme / Gv / Gd (e.g. Diquark_Landau_scheme2_Gv1_Gd1,
Quark_Mesons_PNJL_scheme2_Gv1e-06); the weight scale is NOT in the name, so
saving again (at any weight) overwrites the file.
"""

import os, re, csv, glob, math, argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons, Button

# ============================================================
# CONFIGURATION
# ============================================================

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "Fluc Pressure")

EVEN_ONLY = True
MAX_ORDER = 8

# Strong weighting near mu/T = 0
WEIGHT_SCALE = 0.3          # initial slider value
W_MIN, W_MAX = 0.02, 5.0    # slider range for the weight scale (log)

# ============================================================
# COMMAND LINE
# ============================================================

ap = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description=__doc__,
    epilog="""\
examples:
  python Chi_Fit_Fluc.py
      walk the folder menus and fit one CSV
  python Chi_Fit_Fluc.py --all --folder PNJL --landau yes --scheme 1 --gv 1 --gd 1
      overlay every PNJL state of that group (pick it in the group menu)
  python Chi_Fit_Fluc.py --all --pion --sigma --gv 1e-6 --model NJL
      overlay all NJL pion and sigma files with Gv/Gs = 1e-6
  python Chi_Fit_Fluc.py --versus --gv 1e-6 --model PNJL --scheme 2 --landau no
      quark + mesons vs quark + mesons + diquark, one pair per state""",
)

g_mode = ap.add_argument_group("selection mode")
g_mode.add_argument("--all", action="store_true",
                    help="overlay several files instead of fitting one. Without a "
                         "channel flag: after the folder menus, choose a (Landau, "
                         "scheme, Gv, Gd) group and overlay all its states. With "
                         "--diquark/--pion/--sigma: overlay every matching file, "
                         "no menus (then --gv is required). Ignored with "
                         "--summed/--versus. Default: off (single file)")
for _ch in ("Diquark", "Pion", "Sigma"):
    g_mode.add_argument(f"--{_ch.lower()}", action="store_true",
                        help=f"only folders with a '{_ch}' directory in their path "
                             f"below 'Fluc Pressure' (no folder menus; combines with "
                             f"the other channel flags). Without --all you still pick "
                             f"one file. Overridden by --summed/--versus")
g_mode.add_argument("--summed", choices=["meson", "all"],
                    help="quark mean-field pressure vs quark + fluctuations "
                         "(meson: pion + sigma; all: pion + sigma + diquark), one "
                         "curve pair per model/Landau/scheme/state with all channels "
                         "present. Requires --gv; if a channel has several Gd files, "
                         "narrow with --gd. Default: off")
g_mode.add_argument("--versus", action="store_true",
                    help="quark + pion + sigma (dashed) vs quark + pion + sigma + "
                         "diquark (solid). Requires --gv; cannot be combined with "
                         "--summed. Default: off")

g_where = ap.add_argument_group("where to look")
g_where.add_argument("--model", choices=["NJL", "PNJL"],
                     help="start in 'Fluc Pressure/<MODEL>' only "
                          "(default: both models)")
g_where.add_argument("--folder", metavar="PATH",
                     help="folder relative to 'Fluc Pressure' to start from, e.g. "
                          "'PNJL' or 'PNJL/Pion'; remaining levels are asked in "
                          "menus. With --model the model prefix may be omitted "
                          "(it is an error if PATH starts with the other model). "
                          "Default: 'Fluc Pressure' itself")

g_filt = ap.add_argument_group(
    "filters (match the CSV file name; applied to every mode, default: no filter)")
g_filt.add_argument("--landau", choices=["yes", "no"],
                    help="yes: only PressureWithLandau_* files, no: only Pressure_* files")
g_filt.add_argument("--scheme", type=int, metavar="{1,2}",
                    help="only files of this vertex scheme")
g_filt.add_argument("--gv", metavar="GV/GS",
                    help="only files with this Gv/Gs (compared numerically, so "
                         "1e-6 matches 1e-06). Required by --summed, --versus "
                         "and by --all with a channel flag")
g_filt.add_argument("--gd", metavar="GD/GS",
                    help="only files with this Gd/Gs (compared numerically)")
args = ap.parse_args()

CHANNELS = [c for c in ("Diquark", "Pion", "Sigma") if getattr(args, c.lower())]
if args.all and CHANNELS and args.gv is None:
    ap.error("--all with --diquark/--pion/--sigma needs --gv (e.g. --gv 1 or --gv 1e-6)")

if args.versus:
    if args.summed:
        ap.error("use either --summed or --versus")
    args.summed = "versus"      # same machinery, two sums per set
if args.summed:
    if args.gv is None:
        ap.error("--summed/--versus needs --gv (e.g. --gv 1 or --gv 1e-6)")
    CHANNELS = ["Pion", "Sigma"] + (["Diquark"] if args.summed in ("all", "versus") else [])

SUMMED_NAME = {"meson": "mesons", "all": "all fluc", "versus": "all fluc"}.get(args.summed)

FILTERED = any(v is not None for v in (args.landau, args.scheme, args.gv, args.gd))

# ============================================================
# HELPERS
# ============================================================

NAME_RE = re.compile(
    r"^Pressure(?P<landau>WithLandau)?"
    r"_scheme(?P<scheme>\d+)"
    r"_state(?P<state>\d+)"
    r"_Gv(?P<gv>[^_]+)"
    r"_Gd(?P<gd>.+)\.csv$",
    re.IGNORECASE,
)


def ask(n, prompt):
    choice = int(input(prompt)) - 1
    if choice not in range(n):
        raise ValueError("Invalid selection")
    return choice


def csvs_in(folder):
    return sorted(glob.glob(os.path.join(folder, "Pressure*.csv")))


def has_csvs_below(folder):
    return bool(glob.glob(os.path.join(folder, "**", "Pressure*.csv"), recursive=True))


def same_value(a, b):
    try:
        return math.isclose(float(a), float(b))
    except ValueError:
        return str(a).lower() == str(b).lower()


def parse(path):
    m = NAME_RE.match(os.path.basename(path))
    if not m:
        return None
    return {
        "path": path,
        "landau": m["landau"] is not None,
        "scheme": int(m["scheme"]),
        "state": int(m["state"]),
        "gv": m["gv"],
        "gd": m["gd"],
    }


def channels_in(infos):
    """Channel names (Diquark/Pion/Sigma) of the folders the files sit in."""
    found = []
    for info in infos:
        parts = [x.lower() for x in os.path.relpath(os.path.dirname(info["path"]), ROOT).split(os.sep)]
        for c in ("Diquark", "Pion", "Sigma"):
            if c.lower() in parts and c not in found:
                found.append(c)
    return found


def save_name(infos):
    """Save-file stem, e.g. Sigma_scheme2_Gv1e-06_Gd1 (weight not included).
    Only attributes shared by all files go in; a Landau run adds _Landau,
    a single file adds _state<n>."""
    def shared(key):
        vals = {str(i[key]) for i in infos}
        return vals.pop() if len(vals) == 1 else None
    parts = ["_".join(channels_in(infos)) or "Fluc"]
    landau = shared("landau")
    if landau == "True":
        parts.append("Landau")
    for key, pre in (("scheme", "scheme"), ("gv", "Gv"), ("gd", "Gd")):
        v = shared(key)
        if v is not None:
            parts.append(f"{pre}{v}")
    if len(infos) == 1:
        parts.append(f"state{infos[0]['state']}")
    return "_".join(parts)


def passes(info):
    if args.landau and info["landau"] != (args.landau == "yes"):
        return False
    if args.scheme is not None and info["scheme"] != args.scheme:
        return False
    if args.gv and not same_value(info["gv"], args.gv):
        return False
    if args.gd and not same_value(info["gd"], args.gd):
        return False
    return True


def describe(landau, scheme, gv, gd):
    return (f"{'with Landau' if landau else 'no Landau'} | "
            f"scheme {scheme} | Gv={gv}, Gd={gd}")

# ============================================================
# CHOOSE FOLDER(S) (walk down one level at a time, whatever the names are)
# ============================================================

def choose_folders(start):
    """Walk down one level at a time. Returns a list of folders that directly
    contain CSVs: one folder, or every such folder below a level where 'All'
    was chosen."""

    current = start

    while True:

        subdirs = sorted(
            d for d in os.listdir(current)
            if os.path.isdir(os.path.join(current, d))
            and has_csvs_below(os.path.join(current, d))
        )
        here = csvs_in(current)

        if not subdirs:
            return [current]

        options = (
            ["All (everything below this level)"]
            + (["(CSV files in this folder only)"] if here else [])
            + subdirs
        )

        print(f"\nFolders in '{os.path.relpath(current, HERE)}':\n")
        for i, name in enumerate(options):
            print(f"{i+1}: {name}")

        choice = int(input("\nSelect folder (1-n): ")) - 1
        if choice not in range(len(options)):
            raise ValueError("Invalid selection")

        if choice == 0:
            return sorted({
                os.path.dirname(f)
                for f in glob.glob(os.path.join(current, "**", "Pressure*.csv"), recursive=True)
            })

        if here and choice == 1:
            return [current]

        current = os.path.join(current, options[choice])


if args.model and args.folder:
    # --folder is relative to 'Fluc Pressure'; allow it with or without the model
    rel = args.folder.strip("/")
    if rel.split("/")[0] in ("NJL", "PNJL") and rel.split("/")[0] != args.model:
        ap.error(f"--folder {args.folder} is not inside --model {args.model}")
    start = os.path.join(ROOT, rel if rel.split("/")[0] == args.model
                         else os.path.join(args.model, rel))
elif args.model:
    start = os.path.join(ROOT, args.model)
else:
    start = os.path.join(ROOT, args.folder) if args.folder else ROOT

if not os.path.isdir(start):
    raise FileNotFoundError(f"Folder not found: {start}")
if not has_csvs_below(start):
    raise FileNotFoundError(f"No Pressure*.csv files found in {start}")

if CHANNELS:
    # every folder below `start` named after a chosen channel with pressure CSVs
    wanted = {c.lower() for c in CHANNELS}
    FOLDERS = sorted({
        os.path.dirname(f)
        for f in glob.glob(os.path.join(start, "**", "Pressure*.csv"), recursive=True)
        if wanted & set(os.path.relpath(os.path.dirname(f), ROOT).lower().split(os.sep))
    })
    if not FOLDERS:
        raise FileNotFoundError(
            f"No {'/'.join(CHANNELS)} folders with Pressure*.csv below {start}")
else:
    FOLDERS = choose_folders(start)

# common parent of the chosen folders, used for short labels
BASE = os.path.commonpath(FOLDERS) if len(FOLDERS) > 1 else FOLDERS[0]
folder_rel = os.path.relpath(BASE, ROOT)
if folder_rel == ".":
    folder_rel = "Fluc Pressure"
if len(FOLDERS) > 1:
    folder_rel += f" (all {len(FOLDERS)} folders)"


def short_folder(path):
    rel = os.path.relpath(os.path.dirname(path), BASE)
    return "" if rel == "." else rel


all_files = [f for folder in FOLDERS for f in csvs_in(folder)]
parsed = [p for p in map(parse, all_files) if p]

# ============================================================
# SELECT DATA SOURCES
# ============================================================

if args.summed:

    def model_of(info):
        return os.path.relpath(info["path"], ROOT).split(os.sep)[0]

    def channel_of(info):
        found = channels_in([info])
        return found[0] if found else "?"

    def read_fluc(path):
        """{mu/T: (T array, P array)}, sorted in T."""
        d = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)
        out = {}
        for T, mu, P in d:
            out.setdefault(round(mu / T, 6), {})[int(T)] = P
        return {f: (np.array(sorted(v)), np.array([v[t] for t in sorted(v)]))
                for f, v in out.items()}

    def fluc_at_T(fl, T, f):
        """P at (T, mu = f T) on the stored mu/T value f: exact if computed,
        else PCHIP in T of P/T^4 at fixed mu/T (original behaviour)."""
        if f not in fl:
            return None
        Ts, Ps = fl[f]
        i = np.searchsorted(Ts, T)
        if i < len(Ts) and Ts[i] == T:
            return Ps[i]
        if T < Ts[0] or T > Ts[-1] or len(Ts) < 3:
            return None
        from scipy.interpolate import PchipInterpolator
        return float(PchipInterpolator(Ts, Ps / Ts**4.0)(T)) * T**4

    def fluc_at(fl, T, f):
        """FIX 2: channels can use different mu/T grids (k/9 vs k/19, even
        mixed within one file). If the point is not available in T at this
        mu/T, interpolate P/T^4 in mu/T at this T (PCHIP) instead of dropping
        it, which used to leave only mu/T = 0 and 1 in common."""
        v = fluc_at_T(fl, T, f)
        if v is not None:
            return v
        pts = [(f2, fluc_at_T(fl, T, f2)) for f2 in sorted(fl)]
        pts = [(f2, p / T**4) for f2, p in pts if p is not None]
        if len(pts) < 3 or not (pts[0][0] <= f <= pts[-1][0]):
            return None
        from scipy.interpolate import PchipInterpolator
        xs, ys = zip(*pts)
        return float(PchipInterpolator(xs, ys)(f)) * T**4

    def read_quark(model, state, gv):
        """Mean-field quark P(T, mu) - P_vac, P_vac = P at the lowest T, mu = 0."""
        path = os.path.join(HERE, "MF_Thermodynamics", model, "Raw",
                            f"Thermodynamics_state{state}_Gv{gv}_T0270.csv")
        if not os.path.exists(path):
            return None, path
        d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
        d = d[np.isfinite(d["P"])]
        at0 = np.isclose(d["mu"], 0.0, atol=1e-10)
        P_vac = d["P"][at0][np.argmin(d["T"][at0])]
        return ({(int(round(T)), round(mu, 6)): P - P_vac
                 for T, mu, P in zip(d["T"], d["mu"], d["P"])
                 if np.isclose(T, round(T))}, path)

    # combos (model, landau, scheme, state) -> {channel: info}
    combos = {}
    for info in parsed:
        if passes(info) and channel_of(info) in CHANNELS:
            key = (model_of(info), info["landau"], info["scheme"], info["state"])
            if channel_of(info) in combos.setdefault(key, {}):
                raise RuntimeError(f"two {channel_of(info)} files for {key} "
                                   f"(different Gd?): narrow with --gd")
            combos[key][channel_of(info)] = info
    incomplete = [k for k, v in combos.items() if set(v) != set(CHANNELS)]
    for k in incomplete:
        print(f"skip {k}: missing {sorted(set(CHANNELS) - set(combos[k]))}")
        combos.pop(k)
    if not combos:
        raise FileNotFoundError(f"No complete {'+'.join(CHANNELS)} sets at Gv={args.gv}.")

    keys = sorted(combos, key=lambda k: (k[0], k[3], k[1], k[2]))   # model, state first
    names = ("model", "landau", "scheme", "state")
    fmt = {"model": str, "landau": lambda v: "Landau" if v else "no Landau",
           "scheme": lambda v: f"s{v}", "state": lambda v: f"state {v}"}
    # file-name style (CSV headers, save name): state as a bare number
    hfmt = {"model": str, "landau": lambda v: "Landau" if v else "noLandau",
            "scheme": lambda v: f"scheme{v}", "state": str}
    varying = [i for i, a in enumerate(names) if len({k[i] for k in keys}) > 1]
    q_vary = [i for i in (0, 3) if i in varying]          # quark: model, state only

    def tag(key, idx, sep=" · "):
        return sep.join(fmt[names[i]](key[i]) for i in idx)

    summed_sets = []        # dicts: label, header, points {(T, mu): P}, ls
    quark_cache = {}
    for key in keys:
        model, landau, scheme, state = key
        files = combos[key]
        gv = files[CHANNELS[0]]["gv"]
        if (model, state) not in quark_cache:
            q, qpath = read_quark(model, state, gv)
            if q is None:
                print(f"skip {key}: no quark file {os.path.relpath(qpath, HERE)}")
                quark_cache[(model, state)] = None
                continue
            quark_cache[(model, state)] = {"q": q, "keys": set()}
            qk = (model, state)
            if not args.versus:
                summed_sets.append({
                    "label": "quark" + (" · " + tag(key, q_vary) if q_vary else ""),
                    "header": "_".join([str(key[i]) for i in q_vary] + ["quark"]),
                    "quark_of": qk, "ls": "--"})
        qc = quark_cache[(model, state)]
        if qc is None:
            continue
        flucs = [read_fluc(files[c]["path"]) for c in CHANNELS]
        # target grid: every (T, mu/T) computed in any channel; the others are
        # interpolated in T there (exact where they have the point)
        targets = {(int(T), f) for fl in flucs for f, (Ts, _) in fl.items() for T in Ts}
        # FIX 3: also aim at the quark's own mu grid at those T (channels on
        # another mu/T grid are interpolated there by fluc_at)
        T_fluc = {T for T, _ in targets}
        targets |= {(T, round(mu / T, 6)) for (T, mu) in qc["q"] if T in T_fluc and T > 0}
        points, points_mes, n_interp = {}, {}, 0
        i_mes = [CHANNELS.index(c) for c in ("Pion", "Sigma")]
        for T, f in sorted(targets):
            # FIX: f was rounded to 6 digits, so round(f*T, 6) misses the quark
            # key (e.g. 44.4444 vs 44.444444); snap to the nearest quark mu
            if "mus" not in qc:
                qc["mus"] = {}
                for (Tq, muq) in qc["q"]:
                    qc["mus"].setdefault(Tq, []).append(muq)
                qc["mus"] = {t: np.array(sorted(v)) for t, v in qc["mus"].items()}
            if T not in qc["mus"]:
                continue
            mus = qc["mus"][T]
            j = int(np.argmin(np.abs(mus - f * T)))
            if abs(mus[j] - f * T) > 1e-3:
                continue
            k = (T, mus[j])
            vals = [fluc_at(fl, T, f) for fl in flucs]
            if any(v is None for v in vals):
                continue
            n_interp += sum(f not in fl or T not in fl[f][0] for fl in flucs)
            points[k] = qc["q"][k] + sum(vals)
            points_mes[k] = qc["q"][k] + sum(vals[i] for i in i_mes)
        # FIX 4: a fit needs several mu/T points per T; drop T with fewer than 5
        # (with 2 points the 4-coefficient fit is underdetermined and returns
        # chi_2 = 2 * dP / 4, i.e. a factor ~4 too small)
        nmu = {}
        for (T, mu) in points:
            nmu[T] = nmu.get(T, 0) + 1
        few = {T for T, n in nmu.items() if n < 5}
        if few:
            print(f"{tag(key, range(4))}: dropped {len(few)} T with < 5 mu points")
            points = {k: v for k, v in points.items() if k[0] not in few}
            points_mes = {k: v for k, v in points_mes.items() if k[0] not in few}
        if not points:
            print(f"skip {key}: no (T, mu) shared by quark and fluctuation files")
            continue
        if n_interp:
            print(f"{tag(key, range(4))}: {n_interp} channel values interpolated in T "
                  f"(of {len(points) * len(flucs)})")
        common = set(points)
        qc["keys"] |= common
        if args.versus:     # mesons-only sum on the same (T, mu) points
            summed_sets.append({
                "label": "quark + mesons" + (" · " + tag(key, varying) if varying else ""),
                "header": "_".join([hfmt[names[i]](key[i]) for i in varying]
                                   + ["quark", "mesons"]),
                "points": points_mes,
                "ls": "--"})
        summed_sets.append({
            "label": f"quark + {SUMMED_NAME}" + (" · " + tag(key, varying) if varying else ""),
            "header": "_".join([hfmt[names[i]](key[i]) for i in varying]
                               + ["quark", SUMMED_NAME.replace(" ", "")]),
            "points": points,
            "ls": "-"})
    for ss in summed_sets:      # quark alone on the same (T, mu) as its sums
        if "quark_of" in ss:
            qc = quark_cache[ss["quark_of"]]
            ss["points"] = {k: qc["q"][k] for k in qc["keys"]}
    summed_sets = [ss for ss in summed_sets if ss["points"]]
    if not summed_sets:
        raise FileNotFoundError("Nothing to sum.")

    sources = [(ss["label"], None, ss["header"]) for ss in summed_sets]
    shared = [fmt[names[i]](keys[0][i]) for i in range(3) if i not in varying]
    group_title = (("quark + mesons vs quark + mesons + diquark | " if args.versus else
                    f"quark vs quark + {SUMMED_NAME} ({'+'.join(CHANNELS)}) | ")
                   + " | ".join(shared + [f"Gv={args.gv}"]))
    # e.g. Quark_Mesons_scheme2_Gv1e-06 (model / Landau / scheme only when shared)
    save_tag = "_".join(["Quark", {"meson": "Mesons", "all": "AllFluc",
                                   "versus": "Mesons_vs_AllFluc"}[args.summed]]
                        + [hfmt[names[i]](keys[0][i]) for i in range(3)
                           if i not in varying and not (i == 1 and not keys[0][1])]
                        + [f"Gv{combos[keys[0]][CHANNELS[0]]['gv']}"])
    print(f"\n{len(summed_sets)} curves from {len(keys)} pion/sigma/diquark sets"
          if args.versus else
          f"\n{len(summed_sets)} curves: {len(keys)} quark + {SUMMED_NAME} sets")

elif args.all and CHANNELS:

    members = [info for info in parsed if passes(info)]
    if not members:
        raise FileNotFoundError(
            f"No {'/'.join(CHANNELS)} files match the given filters.")

    def model_of(info):
        return os.path.relpath(info["path"], ROOT).split(os.sep)[0]

    def channel_of(info):
        parts = os.path.relpath(os.path.dirname(info["path"]), ROOT).split(os.sep)
        return next((c for c in CHANNELS if c.lower() in map(str.lower, parts)), "?")

    attrs = {
        "channel": channel_of,
        "model":  model_of,
        "landau": lambda i: "Landau" if i["landau"] else "no Landau",
        "scheme": lambda i: f"s{i['scheme']}",
        "gv":     lambda i: f"Gv={i['gv']}",
        "gd":     lambda i: f"Gd={i['gd']}",
        "state":  lambda i: f"st{i['state']}",
    }
    # label each file only by what differs between the files;
    # what they all share goes into the window title
    varying = [a for a, f in attrs.items() if len({f(i) for i in members}) > 1]
    common = [a for a in attrs if a not in varying]

    def num(v):
        try:
            return float(v)
        except ValueError:
            return math.inf

    members.sort(key=lambda i: (CHANNELS.index(channel_of(i)) if channel_of(i) in CHANNELS
                                else 9, model_of(i), i["landau"], i["scheme"],
                                -num(i["gv"]), num(i["gd"]), i["state"]))

    def label_of(info):
        return " · ".join(attrs[a](info) for a in varying) or attrs["state"](info)

    def header_of(info):
        # CSV column prefix: the state is written as its bare number (no "st")
        return "_".join((str(info["state"]) if a == "state" else
                         attrs[a](info).replace(" ", "").replace("=", ""))
                        for a in varying) or str(info["state"])

    sources = [(label_of(info), info["path"], header_of(info)) for info in members]
    group_title = " | ".join(attrs[a](members[0]) for a in common) or "all"
    if "channel" in varying:
        group_title = "/".join(CHANNELS) + " | " + group_title
    save_tag = save_name(members)
    print(f"\n{len(members)} {'/'.join(CHANNELS)} files")

elif args.all:

    groups = {}
    for info in parsed:
        if passes(info):
            key = (info["landau"], info["scheme"], info["gv"], info["gd"])
            groups.setdefault(key, []).append(info)

    if not groups:
        raise FileNotFoundError(f"No files in '{folder_rel}' match the given filters.")

    keys = sorted(groups)

    print(f"\nAvailable groups in '{folder_rel}':\n")
    for i, key in enumerate(keys):
        found = sorted(
            (short_folder(info["path"]), info["state"]) for info in groups[key]
        )
        states = ", ".join(f"{fo}/{st}" if fo else str(st) for fo, st in found)
        print(f"{i+1}: {describe(*key)}   states [{states}]")

    key = keys[ask(len(keys), "\nSelect group (1-n): ")]
    members = sorted(groups[key], key=lambda info: (short_folder(info["path"]), info["state"]))

    def label_of(info):
        fo = short_folder(info["path"])
        return f"{fo} · state {info['state']}" if fo else f"state {info['state']}"

    def header_of(info):
        fo = short_folder(info["path"])
        return f"{fo}/{info['state']}" if fo else str(info["state"])

    sources = [(label_of(info), info["path"], header_of(info)) for info in members]
    group_title = f"{folder_rel} | {describe(*key)}"

    save_tag = save_name(members)

else:

    candidates = [info["path"] for info in parsed if passes(info)] if FILTERED else all_files

    if not candidates:
        raise FileNotFoundError(f"No files in '{folder_rel}' match the given filters.")

    print(f"\nAvailable pressure files in '{folder_rel}':\n")
    for i, file in enumerate(candidates):
        print(f"{i+1}: {os.path.relpath(file, BASE)}")

    path = candidates[ask(len(candidates), "\nSelect file (1-n): ")]
    info = parse(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    sources = [(stem, path, str(info["state"]) if info else "chi")]
    group_title = os.path.relpath(path, ROOT)
    save_tag = save_name([info]) if info else stem

print("\nSelected:")
for label, path, _ in sources:
    print(f"  {label}: {os.path.relpath(path, HERE) if path else 'summed'}")

MULTI = len(sources) > 1

# ============================================================
# LOAD AND PREPARE DATA (done once per file)
# ============================================================

def load_prepared(csv_path, label, points=None):
    """{T: (x, y, y0)} from a pressure CSV, or from points {(T, mu): P}."""

    if points is not None:
        data = np.array([(T, mu, P) for (T, mu), P in sorted(points.items())])
    else:
        data = np.loadtxt(csv_path, delimiter=",", skiprows=2, ndmin=2)

    T_data = data[:, 0].astype(int)
    MU_data = data[:, 1]
    P_data = data[:, 2]

    prepared = {}   # T -> (x, y, y0)

    for T in np.unique(T_data):

        mask = T_data == T

        x = MU_data[mask] / T
        y = P_data[mask] / T**4

        idx = np.argsort(x)
        x, y = x[idx], y[idx]

        # Require exact mu=0 data
        zero_idx = np.argmin(np.abs(x))

        if not np.isclose(x[zero_idx], 0.0, atol=1e-10):
            print(f"[{label}] Skipping T={T}: no mu=0 point")
            continue

        prepared[int(T)] = (x, y, y[zero_idx])

    return prepared


datasets = []

for k, (label, path, header) in enumerate(sources):
    prep = load_prepared(path, label,
                         summed_sets[k]["points"] if args.summed else None)
    if not prep:
        print(f"[{label}] no usable temperatures, skipped")
        continue
    datasets.append({
        "label": label,
        "header": header,
        "path": path,
        "prepared": prep,
        "temps": np.array(sorted(prep)),
        "visible": True,
        "ls": summed_sets[k]["ls"] if args.summed else "-",
    })

if not datasets:
    raise RuntimeError("No temperatures could be fitted.")

if len(datasets) <= 20:
    cmap = plt.get_cmap("tab10" if len(datasets) <= 10 else "tab20")
    for k, ds in enumerate(datasets):
        ds["color"] = cmap(k % cmap.N)
else:
    cmap = plt.get_cmap("turbo")
    for k, ds in enumerate(datasets):
        ds["color"] = cmap(k / (len(datasets) - 1))

# union of temperatures over all states (for the fit-window slider)
all_T = np.array(sorted(set().union(*(ds["prepared"] for ds in datasets))))

# ============================================================
# POLYNOMIAL ORDERS
# ============================================================

orders = (
    list(range(0, MAX_ORDER + 1, 2))
    if EVEN_ONLY else list(range(MAX_ORDER + 1))
)

fit_orders = [n for n in orders if n > 0]

# ============================================================
# WEIGHTED POLYNOMIAL FIT (re-run whenever the weight changes)
# ============================================================

def fit_dataset(prepared, weight_scale):

    chi, fits = {}, {}

    for T, (x, y, y0) in prepared.items():

        # Gaussian weighting: strongly prioritise low mu/T
        weights = np.exp(-(x / weight_scale)**2)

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
        chi[T] = {n: math.factorial(n) * poly[n] for n in orders}
        fits[T] = (x, y, poly)

    return chi, fits


def refit(weight_scale):
    for ds in datasets:
        ds["chi"], ds["fit"] = fit_dataset(ds["prepared"], weight_scale)


refit(WEIGHT_SCALE)
current_weight = WEIGHT_SCALE

# ============================================================
# PRINT SUSCEPTIBILITIES (for the initial weight scale)
# ============================================================

print(f"\nSusceptibilities (weight scale = {WEIGHT_SCALE:g}):")

for ds in datasets:
    if MULTI:
        print(f"\n===== {ds['label']} =====")
    for T in ds["temps"]:
        print(f"\nT = {T} MeV")
        for n in orders:
            print(f"chi_{n} = {ds['chi'][T][n]:.10e}")

# ============================================================
# CHI_N VS TEMPERATURE (independent y-axes, one line per state)
# ============================================================

fig_chi, axes = plt.subplots(
    len(orders), 1,
    figsize=(11, 3 * len(orders)),
    sharex=True,
    squeeze=False,
)
axes = axes[:, 0]

fig_chi.subplots_adjust(left=0.18, right=0.95, hspace=0.35)

chi_lines = {}   # (label, n) -> Line2D
order_axes = {}  # n -> ax

for ax, n in zip(axes, orders):

    for ds in datasets:
        line, = ax.plot(
            ds["temps"],
            [ds["chi"][T][n] for T in ds["temps"]],
            marker="o",
            markersize=4 if MULTI else 6,
            linewidth=2,
            linestyle=ds["ls"],
            color=ds["color"],
            label=ds["label"],
        )
        chi_lines[(ds["label"], n)] = line

    order_axes[n] = ax
    ax.set_ylabel(rf"$\chi_{{{n}}}$")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel(r"$T$ [MeV]")

if MULTI and len(datasets) <= 12:
    axes[0].legend(fontsize=8, ncol=min(len(datasets), 6), loc="best")


def rescale_chi():
    for ax in axes:
        ax.relim(visible_only=True)
        ax.autoscale_view()
    fig_chi.canvas.draw_idle()


def chi_title(w):
    fig_chi.suptitle(
        f"Susceptibilities vs Temperature — {group_title}\n(weight scale = {w:.3g})"
    )


chi_title(WEIGHT_SCALE)
rescale_chi()

# Order checkboxes (show / hide whole chi_n panels)
rax = fig_chi.add_axes([0.025, 0.35, 0.12, 0.3])
order_labels = [rf"$\chi_{{{n}}}$" for n in orders]
order_check = CheckButtons(rax, order_labels, [True] * len(orders))


def toggle_order(label):
    ax = order_axes[orders[order_labels.index(label)]]
    ax.set_visible(not ax.get_visible())
    fig_chi.canvas.draw_idle()


order_check.on_clicked(toggle_order)

# ============================================================
# INTERACTIVE FIT WINDOW
# ============================================================

fig_fit, ax_fit = plt.subplots(figsize=(12 if MULTI else 10, 7))
fig_fit.subplots_adjust(bottom=0.24, right=(0.78 if len(sources) > 12 else 0.80)
                        if MULTI else 0.95)


def current_index():
    return min(int(temperature_slider.val), len(all_T) - 1)


def plot_temperature(index):

    T = all_T[index]
    ax_fit.clear()

    text_lines = []
    missing = []

    for ds in datasets:

        if not ds["visible"]:
            continue
        if T not in ds["fit"]:
            missing.append(ds["label"])
            continue

        x, y, poly = ds["fit"][T]

        ax_fit.scatter(
            x, y,
            color=ds["color"] if MULTI else "black",
            s=30 if MULTI else 45,
            label=ds["label"] if MULTI else "Numerical data",
            zorder=3,
        )

        xx = np.linspace(min(x), max(x), 300)
        yy = sum(c * xx**n for n, c in poly.items())

        ax_fit.plot(
            xx, yy,
            color=ds["color"] if MULTI else "red",
            linewidth=2,
            linestyle=ds["ls"],
            label=None if MULTI else "Weighted polynomial fit",
        )

        if MULTI:
            text_lines.append(
                f"{ds['label']:>9}: "
                + "  ".join(f"χ{n}={ds['chi'][T][n]: .3e}" for n in orders)
            )
        else:
            text_lines += [rf"$\chi_{{{n}}}={ds['chi'][T][n]:.4e}$" for n in orders]

    ax_fit.set_xlabel(r"$\mu/T$")
    ax_fit.set_ylabel(r"$P/T^4$")

    title = f"Polynomial fit: T = {T} MeV"
    if MULTI:
        title += f"  —  {group_title}"
        if missing:
            title += f"\n(no data at this T: {', '.join(missing)})"
    ax_fit.set_title(title, fontsize=10 if MULTI else 12)

    ax_fit.grid(alpha=0.3)
    # with many files the legend / chi box would cover the plot: the coloured
    # check boxes on the right name the curves instead
    if text_lines and len(datasets) <= 12:
        ax_fit.legend(loc="lower right", fontsize=8 if MULTI else 10)
        ax_fit.text(
            0.02, 0.98,
            "\n".join(text_lines),
            transform=ax_fit.transAxes,
            verticalalignment="top",
            family="monospace" if MULTI else None,
            fontsize=7 if MULTI else 10,
            bbox=dict(facecolor="white", alpha=0.85),
        )

    fig_fit.canvas.draw_idle()


# --- temperature slider ---

slider_ax = fig_fit.add_axes([0.2, 0.10, 0.55, 0.035])

temperature_slider = Slider(
    slider_ax,
    "Temperature index",
    0,
    max(len(all_T) - 1, 1),
    valinit=0,
    valstep=1,
)

temperature_slider.on_changed(lambda value: plot_temperature(current_index()))

# --- weight-scale slider (logarithmic) ---

weight_ax = fig_fit.add_axes([0.2, 0.04, 0.55, 0.035])

weight_slider = Slider(
    weight_ax,
    "Weight scale",
    np.log10(W_MIN),
    np.log10(W_MAX),
    valinit=np.log10(WEIGHT_SCALE),
)

weight_slider.valtext.set_text(f"{WEIGHT_SCALE:.3g}")


def update_weight(logw):

    global current_weight

    w = 10**logw
    current_weight = w
    weight_slider.valtext.set_text(f"{w:.3g}")

    refit(w)

    for ds in datasets:
        for n in orders:
            chi_lines[(ds["label"], n)].set_ydata(
                [ds["chi"][T][n] for T in ds["temps"]]
            )

    chi_title(w)
    rescale_chi()
    plot_temperature(current_index())


weight_slider.on_changed(update_weight)

# --- save T, <state>P, <state>Chi for all states in one CSV ---

SAVE_DIR = os.path.join(BASE, "Susceptibilities")
if args.summed:     # e.g. Fluc Pressure/PNJL/Susceptibilities (Summed)
    SAVE_DIR = os.path.join(BASE, "Susceptibilities (Summed)")
save_status = fig_fit.text(0.5, 0.005, "", ha="center", va="bottom", fontsize=8)


def save_chi_csvs(_event=None):
    """Write <Channel>_scheme<s>_Gv<gv>_Gd<gd>.csv (overwritten on every save,
    whatever the weight) with columns
    T, <state>P (chi0 = P/T^4 at mu=0) for every state, then <state>Chi
    (chi2) for every state. nan where a state has no data at that T."""

    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, f"{save_tag}.csv")

    def value(ds, T, n):
        return f"{ds['chi'][T][n]:.10e}" if T in ds["chi"] else "nan"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["T"]
            + [f"{ds['header']}P" for ds in datasets]
            + [f"{ds['header']}Chi" for ds in datasets]
        )
        for T in all_T:
            writer.writerow(
                [T]
                + [value(ds, T, 0) for ds in datasets]
                + [value(ds, T, 2) for ds in datasets]
            )

    print(f"\nSaved chi0 and chi2 (weight scale = {current_weight:.3g}) to "
          f"{os.path.relpath(path, HERE)}")

    save_status.set_text(f"Saved: {os.path.relpath(path, HERE)}")
    fig_fit.canvas.draw_idle()


save_ax = fig_fit.add_axes([0.83, 0.04, 0.15, 0.095])
save_button = Button(save_ax, "Save χ0, χ2 CSV")
save_button.on_clicked(save_chi_csvs)

# --- state checkboxes (only in --all mode; affect both windows) ---

if MULTI:

    many = len(datasets) > 12
    height = min(0.85 if many else 0.6, 0.045 * len(datasets) + 0.05)
    top = 0.97 if many else 0.85
    sax = fig_fit.add_axes([0.81 if many else 0.83, top - height,
                            0.18 if many else 0.15, height])

    state_check = CheckButtons(
        sax,
        [ds["label"] for ds in datasets],
        [True] * len(datasets),
    )

    for txt, ds in zip(state_check.labels, datasets):
        txt.set_color(ds["color"])
        if many:
            txt.set_fontsize(6)

    def toggle_state(label):
        ds = next(d for d in datasets if d["label"] == label)
        ds["visible"] = not ds["visible"]
        for n in orders:
            chi_lines[(label, n)].set_visible(ds["visible"])
        rescale_chi()
        plot_temperature(current_index())

    state_check.on_clicked(toggle_state)

plot_temperature(0)

# ============================================================
# SHOW WINDOWS
# ============================================================

plt.show()