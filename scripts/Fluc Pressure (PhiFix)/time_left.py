"""Remaining Landau-rerun work (points still to compute) and estimated time, per stage."""
import sys, os, glob, importlib.util
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("r", os.path.join(HERE, "PhiFix_Rerun.py"))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
CP, CD = 0.72, 1.44          # measured s/point with Landau, compiled
stages = [("crossover 100-260", 100, 260, None), ("below 100", 0, 99, None),
          # ("260-300 /10 MeV", 255, 295, [260, 270, 280, 290]),  # only if 300-500 shows a gap
          ("300-500 /20 MeV", 301, 500, list(range(320, 501, 20)))]
def left(ch, fn, lo, hi, Tl):
    if not r.exists(ch, fn): return set()
    d = r.old_points(ch, fn, hi, Tl, lo); d = d[d.mu > 0]
    k = set(zip(d["T"].astype(int), d.mu.round(6)))
    new = os.path.join(HERE, "Fluc Pressure (PhiFix)", "PNJL", ch, fn)
    return k - (r.done_keys(new) if os.path.exists(new) else set())
tot = 0
for name, lo, hi, Tl in stages:
    s = 0
    for S in ("2", "1"):
        for gv in ("1e-06", "1"):
            for st in (5, 6, 2, 3):
                fn = f"PressureWithLandau_scheme{S}_state{st}_Gv{gv}_Gd1.csv"
                s += len(left("Pion", fn, lo, hi, Tl) | left("Sigma", fn, lo, hi, Tl)) * CP
                s += len(left("Diquark", fn, lo, hi, Tl)) * CD
    tot += s
    print(f"{name:18s} {s/3600:5.2f} h")
print(f"TOTAL left        {tot/3600:5.2f} h")
