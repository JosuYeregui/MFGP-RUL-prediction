"""
RUL prognosis demo — single-fidelity GP, PINN vs baseline confidence bounds
===========================================================================

Goal of this script (pre-multi-fidelity motivation):
  1. Train a GP up to a configurable point in the cell's life ("I am here")
     and validate on the remaining future points.
  2. Show that the denser set of points a PINN provides tightens the GP's
     predictive (credible) bounds and improves the extrapolation, relative
     to the sparse baseline degradation-mode estimates.
  3. Let you decide which channel is the TARGET and which are INPUT features.
  4. Empirically probe whether feeding LLI / LAM into the GP actually helps
     the SOH forecast, or only helps as standalone diagnostic trajectories.

Nothing here is multi-fidelity yet — this is the single-fidelity baseline the
recursive Le Gratiet framework will sit on top of.

Swap the PINN block for your real dense PINN vectors where marked TODO.
"""

import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel as C, Matern, WhiteKernel, DotProduct,
)
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)

# ============================================================================
# CONFIG  — this is the panel you tweak
# ============================================================================
CONFIG = {
    "target": "SOH",                 # channel to forecast / put bounds on
    # input features for the TARGET gp. "cycles" is the only feature guaranteed
    # to be known in the future. Adding modes here is the thing we scrutinise.
    "inputs": ["cycles"],
    "train_cutoff_cycles": 440,      # "I am here in my lifetime": train on cycles <= cutoff
    "pkl_path": "./DegradationModes.pkl",
    "filter_pinn_outliers": True,    # drop physically-impossible PINN spikes (see load_data)
    "n_mc": 400,                     # Monte-Carlo samples for uncertainty propagation
}

CHANNELS = ["SOH", "LLI", "LAM_p", "LAM_n"]
CH_LABEL = {"SOH": "SOH (%)", "LLI": "LLI (%)", "LAM_p": "LAM_pe (%)", "LAM_n": "LAM_ne (%)"}

# ============================================================================
# DATA  — load Baseline (sparse, low-fidelity) and PINN (dense) from the pickle.
#
# IMPORTANT: the reference / ground-truth SOH is the BASELINE's SOH, for every
# dataset. Each GP still TRAINS on its own dataset's channels (so "PINN has more
# points" is meaningful), but SOH forecasts are always SCORED and plotted
# against the baseline SOH curve — never against the PINN's own SOH.
# `REF` below is that single source of truth.
# ============================================================================
import pickle

def load_data(path, filter_pinn):
    with open(path, "rb") as f:
        raw = pickle.load(f)

    def pack(d):
        return {k: np.asarray(d[k], float)
                for k in ("cycles", "SOH", "LLI", "LAM_p", "LAM_n")}

    baseline = pack(raw["Baseline"])
    pinn = pack(raw["PINN"])

    dropped = np.array([])
    if filter_pinn:
        # Physically-impossible single-sample PINN spikes (e.g. SOH>101 or <60,
        # LAM_n negative or >60). These are isolated numerical artifacts with
        # clean neighbours; a range guard removes them without touching signal.
        ok = (pinn["SOH"] >= 60) & (pinn["SOH"] <= 101)
        for m in ("LLI", "LAM_p", "LAM_n"):
            ok &= (pinn[m] >= -1.0) & (pinn[m] <= 60.0)
        dropped = pinn["cycles"][~ok]
        pinn = {k: v[ok] for k, v in pinn.items()}

    return baseline, pinn, dropped

baseline, pinn, _dropped = load_data(CONFIG["pkl_path"], CONFIG["filter_pinn_outliers"])
DATASETS = {"baseline": baseline, "PINN": pinn}

# reference SOH curve (baseline) used for ALL scoring/plotting of SOH
REF = {"cycles": baseline["cycles"], "SOH": baseline["SOH"]}

# ============================================================================
# GP machinery
# ============================================================================
def build_kernel():
    # Stationary Matern+White reverts toward the local level with growing
    # variance in extrapolation -- suits the decelerating SOH/mode curves.
    # The "trend" variant adds a DotProduct (linear) term, which lets the mean
    # keep a slope but OVERSHOOTS convex curves like SOH; keep it optional.
    base = (C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0,
                                          length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-4, 1e1)))
    return base

def fit_gp(X, y):
    xs = StandardScaler().fit(X)
    gp = GaussianProcessRegressor(
        kernel=build_kernel(), normalize_y=True,
        n_restarts_optimizer=8, alpha=1e-10, random_state=0,
    ).fit(xs.transform(X), y)
    return gp, xs

def predict(gp, xs, X):
    m, s = gp.predict(xs.transform(X), return_std=True)
    return m, s

def split(ds, cutoff):
    tr = ds["cycles"] <= cutoff
    te = ~tr
    return tr, te

def metrics(y_true, mean, std):
    rmse = float(np.sqrt(np.mean((y_true - mean) ** 2)))
    width = float(np.mean(2 * 1.96 * std))            # mean 95% interval width
    cover = float(np.mean(np.abs(y_true - mean) <= 1.96 * std))
    return rmse, width, cover


def forecast(target, inputs, cutoff, dataset="PINN"):
    """Generic entry point: pick ANY target channel and ANY input feature set.

    Returns (mean, std) on the held-out future checkpoints and the metrics
    tuple (rmse, width, coverage) against the baseline ground-truth points.
    If `inputs` contains modes, future mode values are FORECAST from cycles and
    their uncertainty is propagated (the honest, deployable path -- no leakage).
    """
    ds = DATASETS[dataset]
    tr, _ = split(ds, cutoff)
    btr, bte = split(baseline, cutoff)
    y_true = baseline["SOH" if target == "SOH" else target][bte]

    gp, xs = fit_gp(np.column_stack([ds[f][tr] for f in inputs]), ds[target][tr])

    if inputs == ["cycles"]:
        m, s = predict(gp, xs, baseline["cycles"][bte].reshape(-1, 1))
        return m, s, metrics(y_true, m, s)

    # forecast any non-cycle inputs from cycles, propagate by Monte-Carlo
    sub = {f: fit_gp(ds["cycles"][tr].reshape(-1, 1), ds[f][tr])
           for f in inputs if f != "cycles"}
    S = CONFIG["n_mc"]
    mm = np.zeros((S, len(y_true))); vv = np.zeros((S, len(y_true)))
    for i in range(S):
        cols = []
        for f in inputs:
            if f == "cycles":
                cols.append(baseline["cycles"][bte])
            else:
                g, sc = sub[f]
                pm, ps = predict(g, sc, baseline["cycles"][bte].reshape(-1, 1))
                cols.append(rng.normal(pm, ps))
        pm, ps = predict(gp, xs, np.column_stack(cols))
        mm[i] = pm; vv[i] = ps ** 2
    mean = mm.mean(0); std = np.sqrt(vv.mean(0) + mm.var(0))
    return mean, std, metrics(y_true, mean, std)

# ============================================================================
# PART 1 — per-channel cycles->channel forecast, baseline vs PINN
# ============================================================================
def part1_channel_bounds(cutoff):
    grid = np.linspace(0, baseline["cycles"].max(), 300).reshape(-1, 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    rows = []
    for ax, ch in zip(axes.ravel(), CHANNELS):
        for name, color in [("baseline", "#c1121f"), ("PINN", "#1d4e89")]:
            ds = DATASETS[name]
            tr, te = split(ds, cutoff)
            gp, xs = fit_gp(ds["cycles"][tr].reshape(-1, 1), ds[ch][tr])
            gm, gs = predict(gp, xs, grid)
            ax.plot(grid.ravel(), gm, color=color, lw=1.8, label=f"{name} mean")
            ax.fill_between(grid.ravel(), gm - 1.96 * gs, gm + 1.96 * gs,
                            color=color, alpha=0.12)
            ax.scatter(ds["cycles"][tr], ds[ch][tr], s=16, color=color, zorder=5)
            # validate against the *baseline* future points (the ground-truth checkpoints)
            btr, bte = split(baseline, cutoff)
            vm, vs = predict(gp, xs, baseline["cycles"][bte].reshape(-1, 1))
            r, w, c = metrics(baseline[ch][bte], vm, vs)
            rows.append((ch, name, r, w, c, int(tr.sum())))
        ax.scatter(baseline["cycles"][~split(baseline, cutoff)[0]],
                   baseline[ch][~split(baseline, cutoff)[0]],
                   s=45, facecolors="none", edgecolors="k", linewidths=1.3,
                   zorder=6, label="future (held-out)")
        ax.axvline(cutoff, color="gray", ls="--", lw=1)
        ax.set_title(CH_LABEL[ch]); ax.set_xlabel("cycles"); ax.grid(alpha=.25)
        if ch == "SOH":
            ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    #fig.savefig("/home/claude/fig1_channel_bounds.png", dpi=130)
    #plt.close(fig)
    plt.show()
    return rows

# ============================================================================
# PART 2 — does feeding LLI/LAM into the SOH GP help the SOH forecast?
# Three ways to predict SOH on the held-out future, using the PINN dataset:
#   (A) cycles-only                       -> honest, deployable
#   (B) cycles + TRUE future modes        -> LEAKAGE (upper bound, not deployable)
#   (C) cycles + FORECAST modes (+unc.)   -> honest use of modes
# ============================================================================
def fit_soh_gp(ds, tr, feats):
    X = np.column_stack([ds[f][tr] for f in feats])
    return fit_gp(X, ds["SOH"][tr])

def part2_modes_help_soh(cutoff, feats_full=("cycles", "LLI", "LAM_p", "LAM_n"),
                         n_mc=400, train_set="PINN"):
    ds = DATASETS[train_set]                      # use the dense set for training
    tr, _ = split(ds, cutoff)
    btr, bte = split(baseline, cutoff)
    Xv_cycles = baseline["cycles"][bte].reshape(-1, 1)
    y_true = baseline["SOH"][bte]

    out = {}

    # (A) cycles-only
    gpA, xsA = fit_soh_gp(ds, tr, ["cycles"])
    mA, sA = predict(gpA, xsA, Xv_cycles)
    out["A cycles-only"] = metrics(y_true, mA, sA)

    # (B) cycles + TRUE future modes  (leakage)
    gpB, xsB = fit_soh_gp(ds, tr, feats_full)

    # (C) cycles + FORECAST modes, propagate uncertainty by Monte-Carlo
    mode_gps = {}
    for f in feats_full:
        if f == "cycles":
            continue
        mode_gps[f] = fit_gp(ds["cycles"][tr].reshape(-1, 1), ds[f][tr])
    # sample each future mode from its own GP posterior, push through SOH GP
    means = np.zeros((n_mc, len(y_true)))
    vars = np.zeros((n_mc, len(y_true)))
    for i in range(n_mc):
        cols = []
        for f in feats_full:
            if f == "cycles":
                cols.append(baseline["cycles"][bte])
            else:
                g, sc = mode_gps[f]
                mm, ss = predict(g, sc, Xv_cycles)
                cols.append(rng.normal(mm, ss))
        Xs = np.column_stack(cols)
        m, s = predict(gpB, xsB, Xs)
        means[i] = m
        vars_i = s ** 2
        vars[i] = vars_i
    mC = means.mean(0)
    sC = np.sqrt(vars.mean(0) + means.var(0))       # law of total variance
    out["C cycles+FORECAST modes"] = metrics(y_true, mC, sC)

    # focused plot
    grid = np.linspace(0, baseline["cycles"].max(), 300).reshape(-1, 1)
    gm, gs = predict(gpA, xsA, grid)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(grid.ravel(), gm, "#1d4e89", lw=1.8, label="A: cycles-only mean")
    ax.fill_between(grid.ravel(), gm - 1.96 * gs, gm + 1.96 * gs,
                    color="#1d4e89", alpha=0.12, label="A: 95% band")
    ax.errorbar(baseline["cycles"][bte] + 6, mC, yerr=1.96 * sC, fmt="^",
                color="#e76f51", capsize=3, label="C: +FORECAST modes")
    ax.scatter(baseline["cycles"][btr], baseline["SOH"][btr], s=20,
               color="k", label="train checkpoints")
    ax.scatter(baseline["cycles"][bte], y_true, s=55, facecolors="none",
               edgecolors="k", linewidths=1.3, label="future truth")
    ax.axvline(cutoff, color="gray", ls="--", lw=1)
    ax.set_xlabel("cycles"); ax.set_ylabel("SOH (%)"); ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    #fig.savefig("/home/claude/fig2_modes_help_soh.png", dpi=130)
    #plt.close(fig)
    plt.show()
    return out

# ============================================================================
if __name__ == "__main__":
    cutoff = CONFIG["train_cutoff_cycles"]

    print("=" * 74)
    print("DATA  (reference SOH = baseline SOH, for every dataset)")
    print("=" * 74)
    print(f"baseline: {len(baseline['cycles']):4d} pts, cycles "
          f"{baseline['cycles'].min():.0f}-{baseline['cycles'].max():.0f}")
    print(f"PINN    : {len(pinn['cycles']):4d} pts, cycles "
          f"{pinn['cycles'].min():.0f}-{pinn['cycles'].max():.0f}")
    if CONFIG["filter_pinn_outliers"] and _dropped.size:
        print(f"dropped {_dropped.size} PINN outlier point(s) at cycles "
              f"{[int(x) for x in _dropped]}  (set filter_pinn_outliers=False to keep)")
    print()

    print("=" * 74)
    print(f"PART 1  cycles -> channel forecast, baseline vs PINN  (cutoff={cutoff})")
    print("=" * 74)
    print(f"{'channel':7} {'set':9} {'RMSE':>8} {'meanCIwidth':>12} {'cover':>7} {'n_tr':>5}")
    for ch, name, r, w, c, n in part1_channel_bounds(cutoff):
        print(f"{ch:7} {name:9} {r:8.3f} {w:12.3f} {c:7.2f} {n:5d}")

    print()
    print("=" * 74)
    print("PART 2  does LLI/LAM help the SOH forecast?  (reference = baseline SOH)")
    print("=" * 74)
    for ts in ("PINN", "baseline"):
        res = part2_modes_help_soh(cutoff, n_mc=CONFIG["n_mc"], train_set=ts)
        print(f"-- trained on {ts} --")
        print(f"{'method':28} {'RMSE':>8} {'meanCIwidth':>12} {'cover':>7}")
        for k, (r, w, c) in res.items():
            print(f"{k:28} {r:8.3f} {w:12.3f} {c:7.2f}")
        print()
    print()
    print("=" * 74)
    print(f"CONFIG scenario: target={CONFIG['target']}  inputs={CONFIG['inputs']}")
    print("=" * 74)
    _, _, (r, w, c) = forecast(CONFIG["target"], CONFIG["inputs"], cutoff)
    print(f"RMSE={r:.3f}  mean95%width={w:.3f}  coverage={c:.2f}")