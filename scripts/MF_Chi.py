#!/usr/bin/env python3
"""Even-order quark-number susceptibilities chi_2..chi_8 from the cached
mean-field pressure (MF_EOS.py output), by a weighted even-polynomial fit of
(P - P(T, mu=0))/T^4 in mu/T at each temperature. Interactive; see --help.
"""
import os, re, glob, math, argparse
import numpy as np
import matplotlib.pyplot as plt
import csv
from matplotlib.widgets import Slider, CheckButtons, Button

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_ORDER, WEIGHT_SCALE = 8, 0.1          # WEIGHT_SCALE = initial slider value
W_MIN, W_MAX = 0.02, 5.0                  # slider range for the weight scale (log)
orders = [2, 4, 6, 8]                     # orders used in the fit
SHOWN_ALL = [2, 4]                        # orders shown with --all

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
Even-order susceptibilities from fits of (P-P0)/T^4 in mu/T.

Interactive: lists every folder under MF_Thermodynamics/ that holds CSVs
(normally MF_Thermodynamics/<model>/Raw/) and asks for one, then asks for a
file Thermodynamics_state<s>_Gv<gv>_T0<T0>.csv (columns T, mu, P; written by
MF_EOS.py, e.g. with --chi).

For every T with a mu = 0 point and >= 5 points, y = (P(T,mu) - P(T,0))/T^4 vs
x = mu/T is fitted by c2 x^2 + c4 x^4 + c6 x^6 + c8 x^8 with weights
exp(-(x/w)^2); chi_n = n! c_n. The weight scale w starts at 0.1 and is
changed with a log slider (0.02..5) in the fit window, which also has a
slider over T. A second window shows chi_2..chi_8 vs T (checkboxes toggle
orders). chi values for the starting w are printed to the terminal.

With --all a "Save chi_2 CSV" button writes
  MF_Thermodynamics/<model>/Susceptibilities/Chi2_Gv<gv>_T0<T0>_w<w>.csv
(columns T and one per state) for the current weight scale. Without --all
nothing is written.""",
    epilog="""\
examples:
  python MF_Chi.py          # one file: chi_2..chi_8 vs T, interactive fit
  python MF_Chi.py --all    # all states of one Gv/T0 group: chi_2, chi_4""",
)
parser.add_argument(
    "--all", action="store_true",
    help="instead of one file, choose a (Gv, T0) group in the selected folder "
         "and fit every state of it; plot chi_2 and chi_4 for all states "
         "together and enable saving chi_2 to CSV"
)
args = parser.parse_args()

# ============================================================
# FIND FOLDERS AUTOMATICALLY
# ============================================================

ROOT = os.path.join(HERE, "MF_Thermodynamics")

folders = sorted(
    p for p, dirs, files in os.walk(ROOT)
    if any(f.endswith(".csv") for f in files)
)
if not folders: raise FileNotFoundError("No folders containing CSV files found.")

print("\nAVAILABLE FOLDERS:\n")
for i,f in enumerate(folders): print(f"{i+1}: {os.path.relpath(f,HERE)}")

choice = int(input("\nSelect folder (1-N): "))-1
if choice not in range(len(folders)): raise ValueError("Invalid folder selection.")

DATA_DIR = folders[choice]

# ============================================================
# SELECT CSV (one file, or one Gv/T0 group with --all)
# ============================================================

files = sorted(glob.glob(os.path.join(DATA_DIR,"*.csv")))
if not files: raise FileNotFoundError("No CSV files found.")

FILE_RE = re.compile(r"^Thermodynamics_state(.+?)_Gv(.+?)_T0(.+?)\.csv$")

def as_number(text):
    try: return float(text)
    except ValueError: return math.inf

if not args.all:
    print("\nAVAILABLE FILES:\n")
    for i,f in enumerate(files): print(f"{i+1}: {os.path.basename(f)}")

    choice = int(input("\nSelect pressure file (1-N): "))-1
    if choice not in range(len(files)): raise ValueError("Invalid file selection.")

    CSV = files[choice]
    print(f"\nSelected: {CSV}")

else:
    groups = {}
    for f in files:
        m = FILE_RE.match(os.path.basename(f))
        if m: groups.setdefault((m.group(2),m.group(3)),[]).append((m.group(1),f))
    if not groups:
        raise FileNotFoundError(
            "No files named Thermodynamics_state<N>_Gv<gv>_T0<T0>.csv in this folder."
        )

    keys = sorted(groups,key=lambda k:(as_number(k[0]),as_number(k[1])))

    print("\nAVAILABLE Gv / T0 GROUPS:\n")
    for i,(gv,T0) in enumerate(keys):
        states = sorted((s for s,_ in groups[(gv,T0)]),key=as_number)
        print(f"{i+1}: Gv={gv}, T0={T0}   (states: {', '.join(states)})")

    choice = int(input("\nSelect group (1-N): "))-1
    if choice not in range(len(keys)): raise ValueError("Invalid group selection.")

    GROUP = keys[choice]
    datasets = sorted(groups[GROUP],key=lambda sf:as_number(sf[0]))
    print(f"\nSelected: Gv={GROUP[0]}, T0={GROUP[1]}, {len(datasets)} states")

# ============================================================
# LOAD DATA, VACUUM SUBTRACTION, PER-TEMPERATURE PREPARATION
# ============================================================

def load_prepared(csv_path, tag=""):
    """Return {T: (x, y, y0)} with x = mu/T and y = (P-P0)/T^4."""
    data = np.atleast_1d(np.genfromtxt(csv_path,delimiter=",",names=True,dtype=float,encoding=None))
    if not data.dtype.names: raise ValueError("CSV must contain headers.")

    def col(*names):
        for name in data.dtype.names:
            if name.lower().strip() in names: return np.asarray(data[name],dtype=float)
        raise ValueError(f"Missing column {names}. Available: {data.dtype.names}")

    T_data,MU_data,P_data = col("t"),col("mu"),col("p","pressure")
    valid = np.isfinite(T_data)&np.isfinite(MU_data)&np.isfinite(P_data)
    T_data,MU_data,P_data = T_data[valid],MU_data[valid],P_data[valid]
    all_temperatures = np.sort(np.unique(T_data))

    # (P-P0)/T^4 with P0 = P(T, mu=0)
    P_norm = np.full(len(P_data),np.nan)

    for T in all_temperatures:
        mask = np.isclose(T_data,T)
        zero = np.where(mask&np.isclose(MU_data,0,atol=1e-10))[0]
        if not len(zero):
            print(f"{tag}Skipping T={T:g}: no mu=0 point."); continue
        P0 = P_data[zero[0]]
        P_norm[mask] = (P_data[mask]-P0)/T**4

    prepared = {}   # T -> (x, y, y0)

    for T in all_temperatures:
        mask = np.isclose(T_data,T)&np.isfinite(P_norm)
        x,y = MU_data[mask]/T,P_norm[mask]
        idx = np.argsort(x); x,y = x[idx],y[idx]
        if len(x)<len(orders)+1 or not np.any(np.isclose(x,0,atol=1e-10)):
            print(f"{tag}Skipping T={T:g}: insufficient points."); continue
        prepared[T] = (x,y,y[np.argmin(np.abs(x))])

    return prepared

# ============================================================
# WEIGHTED EVEN POLYNOMIAL FIT (re-run whenever the weight changes)
# ============================================================

def fit_all(prepared, weight_scale):
    chi,fit = {},{}
    for T,(x,y,y0) in prepared.items():
        weights = np.exp(-(x/weight_scale)**2)
        A = np.column_stack([x**n for n in orders])
        coeff,*_ = np.linalg.lstsq(A*np.sqrt(weights[:,None]),(y-y0)*np.sqrt(weights),rcond=None)
        poly = {0:y0,**dict(zip(orders,coeff))}
        chi[T] = {n:math.factorial(n)*poly[n] for n in orders}
        fit[T] = (x,y,poly)
    return chi,fit

# ============================================================
# SINGLE FILE
# ============================================================

if not args.all:
    prepared = load_prepared(CSV)
    if not prepared: raise RuntimeError("No temperatures could be fitted.")
    temperatures = np.array(sorted(prepared))

    chi_results,fit_results = fit_all(prepared,WEIGHT_SCALE)

    print(f"\nWeight scale = {WEIGHT_SCALE:g}")
    for T in temperatures:
        print(f"\nT={T:g} MeV")
        for n in orders: print(f"chi_{n}={chi_results[T][n]:.10e}")

    # --- chi vs temperature ---
    fig_chi,axes = plt.subplots(4,1,figsize=(10,8),sharex=True)
    fig_chi.subplots_adjust(left=.13,right=.97,top=.94,bottom=.08,hspace=.22)
    lines = {}

    for ax,n in zip(axes,orders):
        line, = ax.plot(temperatures,[chi_results[T][n] for T in temperatures],"o-",lw=1.8,ms=4)
        lines[n]=(ax,line); ax.set_ylabel(rf"$\chi_{n}$"); ax.grid(alpha=.3)

    axes[-1].set_xlabel(r"$T$ [MeV]")

    def chi_title(w): fig_chi.suptitle(f"Even-Order Susceptibilities (weight scale = {w:.3g})")
    chi_title(WEIGHT_SCALE)

    rax = fig_chi.add_axes([.015,.35,.10,.25])
    labels = [rf"$\chi_{{{n}}}$" for n in orders]
    check = CheckButtons(rax,labels,[True]*len(orders))

    def toggle(label):
        ax,line = lines[orders[labels.index(label)]]
        visible = not line.get_visible()
        line.set_visible(visible); ax.set_visible(visible)
        fig_chi.canvas.draw_idle()

    check.on_clicked(toggle)

    # --- interactive fit ---
    fig_fit,ax_fit = plt.subplots(figsize=(9,6))
    fig_fit.subplots_adjust(bottom=.22)

    def plot_temperature(index):
        T = temperatures[index]; x,y,poly = fit_results[T]
        ax_fit.clear()
        ax_fit.scatter(x,y,color="black",s=25,label="Numerical data")
        xx = np.linspace(min(x),max(x),400)
        yy = sum(c*xx**n for n,c in poly.items())
        ax_fit.plot(xx,yy,"r-",lw=2,label="Weighted fit")
        ax_fit.set_xlabel(r"$\mu/T$")
        ax_fit.set_ylabel(r"$(P-P_0)/T^4$")
        ax_fit.set_title(f"T={T:g} MeV")
        ax_fit.grid(alpha=.3); ax_fit.legend()
        text = "\n".join(rf"$\chi_{n}={chi_results[T][n]:.3e}$" for n in orders)
        ax_fit.text(.03,.97,text,transform=ax_fit.transAxes,va="top",bbox=dict(facecolor="white",alpha=.85))
        fig_fit.canvas.draw_idle()

    plot_temperature(0)

    slider_ax = fig_fit.add_axes([.2,.085,.65,.025])
    slider = Slider(slider_ax,"T index",0,len(temperatures)-1,valinit=0,valstep=1)
    slider.on_changed(lambda v:plot_temperature(int(v)))

    w_ax = fig_fit.add_axes([.2,.035,.65,.025])
    w_slider = Slider(w_ax,"Weight scale",np.log10(W_MIN),np.log10(W_MAX),valinit=np.log10(WEIGHT_SCALE))
    w_slider.valtext.set_text(f"{WEIGHT_SCALE:.3g}")

    def update_weight(logw):
        global chi_results,fit_results
        w = 10**logw
        w_slider.valtext.set_text(f"{w:.3g}")
        chi_results,fit_results = fit_all(prepared,w)
        for n,(ax,line) in lines.items():
            line.set_ydata([chi_results[T][n] for T in temperatures])
            ax.relim(); ax.autoscale_view()
        chi_title(w)
        fig_chi.canvas.draw_idle()
        plot_temperature(int(slider.val))

    w_slider.on_changed(update_weight)

# ============================================================
# ALL STATES (--all): chi_2 and chi_4 only
# ============================================================

else:
    states,prepared_by_state = [],{}
    for state,path in datasets:
        print(f"\nState {state}: {os.path.basename(path)}")
        p = load_prepared(path,f"State {state}: ")
        if p: states.append(state); prepared_by_state[state] = p
        else: print(f"State {state}: no temperatures could be fitted, left out.")
    if not states: raise RuntimeError("No state could be fitted.")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_of = {st:colors[k%len(colors)] for k,st in enumerate(states)}
    temps_by_state = {st:np.array(sorted(prepared_by_state[st])) for st in states}
    key_of = {st:{round(float(T),8):T for T in prepared_by_state[st]} for st in states}
    T_union = np.array(sorted({r for st in states for r in key_of[st]}))

    def fit_states(w): return {st:fit_all(prepared_by_state[st],w) for st in states}
    results = fit_states(WEIGHT_SCALE)   # state -> (chi, fit)

    print(f"\nWeight scale = {WEIGHT_SCALE:g}")
    for st in states:
        print(f"\nSTATE {st}")
        for T in temps_by_state[st]:
            print(f"T={T:g} MeV  " + "  ".join(
                f"chi_{n}={results[st][0][T][n]:.10e}" for n in SHOWN_ALL))

    # --- chi_2 and chi_4 vs temperature, all states ---
    fig_chi,axes = plt.subplots(len(SHOWN_ALL),1,figsize=(10,7),sharex=True)
    fig_chi.subplots_adjust(left=.13,right=.97,top=.93,bottom=.09,hspace=.15)
    lines = {}

    for ax,n in zip(axes,SHOWN_ALL):
        for st in states:
            Ts = temps_by_state[st]
            line, = ax.plot(Ts,[results[st][0][T][n] for T in Ts],"o-",lw=1.8,ms=4,
                            color=color_of[st],label=f"State {st}")
            lines[(n,st)] = (ax,line)
        ax.set_ylabel(rf"$\chi_{n}$"); ax.grid(alpha=.3)

    axes[0].legend(fontsize=8,ncol=2)
    axes[-1].set_xlabel(r"$T$ [MeV]")

    def chi_title(w):
        fig_chi.suptitle(f"$G_v$={GROUP[0]}, $T_0$={GROUP[1]} | "
                         f"Susceptibilities (weight scale = {w:.3g})")
    chi_title(WEIGHT_SCALE)

    # --- interactive fit, all states at the selected T ---
    fig_fit,ax_fit = plt.subplots(figsize=(9,6))
    fig_fit.subplots_adjust(bottom=.22)

    def plot_temperature(index):
        r = T_union[index]
        ax_fit.clear()
        text = []
        for st in states:
            if r not in key_of[st]: continue
            T = key_of[st][r]
            x,y,poly = results[st][1][T]
            c = color_of[st]
            ax_fit.scatter(x,y,color=c,s=20)
            xx = np.linspace(min(x),max(x),400)
            yy = sum(cf*xx**n for n,cf in poly.items())
            ax_fit.plot(xx,yy,"-",color=c,lw=2,label=f"State {st}")
            chi = results[st][0][T]
            text.append(f"State {st}: " + ", ".join(
                rf"$\chi_{n}={chi[n]:.3e}$" for n in SHOWN_ALL))
        ax_fit.set_xlabel(r"$\mu/T$")
        ax_fit.set_ylabel(r"$(P-P_0)/T^4$")
        ax_fit.set_title(f"T={r:g} MeV  (points: data, lines: weighted fit)")
        ax_fit.grid(alpha=.3)
        if text:
            ax_fit.legend(loc="lower right")
            ax_fit.text(.03,.97,"\n".join(text),transform=ax_fit.transAxes,va="top",
                        fontsize=8,bbox=dict(facecolor="white",alpha=.85))
        fig_fit.canvas.draw_idle()

    plot_temperature(0)

    slider_ax = fig_fit.add_axes([.2,.085,.5,.025])
    slider = Slider(slider_ax,"T",0,len(T_union)-1,valinit=0,valstep=1)
    slider.valtext.set_text(f"{T_union[0]:g}")

    def update_T(v):
        slider.valtext.set_text(f"{T_union[int(v)]:g}")
        plot_temperature(int(v))

    slider.on_changed(update_T)

    w_ax = fig_fit.add_axes([.2,.035,.5,.025])
    w_slider = Slider(w_ax,"Weight scale",np.log10(W_MIN),np.log10(W_MAX),valinit=np.log10(WEIGHT_SCALE))
    w_slider.valtext.set_text(f"{WEIGHT_SCALE:.3g}")
    current_w = WEIGHT_SCALE

    def update_weight(logw):
        global results,current_w
        w = 10**logw
        current_w = w
        w_slider.valtext.set_text(f"{w:.3g}")
        results = fit_states(w)
        for (n,st),(ax,line) in lines.items():
            line.set_ydata([results[st][0][T][n] for T in temps_by_state[st]])
        for ax in axes: ax.relim(); ax.autoscale_view()
        chi_title(w)
        fig_chi.canvas.draw_idle()
        plot_temperature(int(slider.val))

    w_slider.on_changed(update_weight)

    # --- save chi_2 for all states at the current weight ---
    SAVE_DIR = os.path.join(os.path.dirname(DATA_DIR),"Susceptibilities")
    save_status = fig_fit.text(.5,.005,"",ha="center",va="bottom",fontsize=8)

    def save_chi2(_event=None):
        os.makedirs(SAVE_DIR,exist_ok=True)
        path = os.path.join(
            SAVE_DIR,f"Chi2_Gv{GROUP[0]}_T0{GROUP[1]}_w{current_w:.3g}.csv"
        )
        with open(path,"w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["T"]+states)
            for r in T_union:
                row = [f"{r:g}"]
                for st in states:
                    T = key_of[st].get(r)
                    row.append(f"{results[st][0][T][2]:.10e}" if T is not None else "nan")
                writer.writerow(row)
        print(f"Saved chi_2 (weight scale = {current_w:.3g}) to {path}")
        save_status.set_text(f"Saved: {os.path.relpath(path,HERE)}")
        fig_fit.canvas.draw_idle()

    save_ax = fig_fit.add_axes([.82,.035,.15,.075])
    save_button = Button(save_ax,"Save "+r"$\chi_2$"+" CSV")
    save_button.on_clicked(save_chi2)

plt.show()