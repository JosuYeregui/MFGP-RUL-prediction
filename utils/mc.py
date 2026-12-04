import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NPZ_PATH = os.path.join(os.path.dirname(__file__), "monte_carlo_knee_results.npz")
NPZ_LEGACY = os.path.join(os.path.dirname(__file__), "monte_carlo_results.npz")
# knee ensemble refitted to also match LAM_p (FastAging_Tool/mc_knee_modes/)
NPZ_MODES = os.path.join(os.path.dirname(__file__), "monte_carlo_modes_results.npz")

MC_MODE_ORDER = ("LAM_n", "LAM_p", "LLI")

PARAMS = ("D_ec", "Beta_n", "Beta_p", "k_plating")

SOH_FLOOR = 20.0      # 80% SOH
MODE_FLOOR = -0.5
MODE_CEIL = 120.0
MIN_POINTS = 40
USABLE_SOH = 101.0


def _valid_length(soh, modes):
    bad = ((soh < SOH_FLOOR) | (soh > 101.0)
           | (modes < MODE_FLOOR).any(0) | (modes > MODE_CEIL).any(0))
    j = np.flatnonzero(bad)
    n = int(j[0]) if j.size else len(soh)

    # A stopped solver holds the last value: find the first run of >=3 identical consecutive samples and cut there
    d = np.abs(np.diff(soh[:n]))
    stuck = np.flatnonzero(d < 1e-10)
    if stuck.size:
        for run in np.split(stuck, np.flatnonzero(np.diff(stuck) != 1) + 1):
            if len(run) >= 3:
                n = min(n, int(run[0]) + 1)
                break
    return n


def load(path=NPZ_LEGACY, mode_order=MC_MODE_ORDER, channels=None, factor=1.):
    """Return the cleaned low-fidelity ensemble."""
    if channels is None:
        channels = ["SOH", "LLI", "LAM_p", "LAM_n"]
    z = np.load(path)
    grid = np.asarray(z["grid"], float) * factor
    Q = np.asarray(z["Q"], float)
    modes = np.asarray(z["modes"], float)
    soh = Q / Q[:, :1] * 100.0

    by_name = {"SOH": 100.0 - soh}
    for j, nm in enumerate(mode_order):
        by_name[nm] = modes[:, j, :]
    dmg_all = np.stack([by_name[c] for c in channels], axis=1)   # (K, C, T)

    nval = np.array([_valid_length(soh[i], modes[i]) for i in range(len(soh))])
    reaches = np.array([soh[i, :nval[i]].min() <= USABLE_SOH if nval[i] else False
                        for i in range(len(soh))])
    keep = np.flatnonzero((nval >= MIN_POINTS) & reaches)

    dmg = dmg_all[keep].copy()
    for a, i in enumerate(keep):                      # mask the invalid tail
        dmg[a, :, nval[i]:] = np.nan

    theta = np.column_stack([np.log10(np.asarray(z[p], float)) for p in PARAMS])[keep]
    return {"grid": grid, "dmg": dmg, "nvalid": nval[keep], "theta": theta,
            "keep": keep, "channels": list(channels), "params": list(PARAMS)}


def load_combined(paths=(NPZ_PATH, NPZ_LEGACY), mode_order=MC_MODE_ORDER, channels=None):
    """ To load combined paths, mostly used to add the linear and knee informed"""
    parts = [load(paths[0], mode_order, channels, factor=1), load(paths[1], mode_order, channels, factor=1)]
    #parts = [load(paths[0], mode_order, channels, factor=0.5), load(paths[1], mode_order, channels, factor=2.5)]
    grid = np.unique(np.concatenate([parts[0]["grid"], parts[1]["grid"]]))

    dmg, nvalid = [], []
    for e in parts:
        d = np.full(e["dmg"].shape[:2] + grid.shape, np.nan)
        n = np.empty(len(d), int)
        for a in range(len(d)):
            T = int(e["nvalid"][a])
            xs = e["grid"][:T]
            n[a] = np.searchsorted(grid, xs[-1], side="right")
            for c in range(d.shape[1]):
                d[a, c, :n[a]] = np.interp(grid[:n[a]], xs, e["dmg"][a, c, :T])
        dmg.append(d)
        nvalid.append(n)

    return {"grid": grid, "dmg": np.concatenate(dmg), "nvalid": np.concatenate(nvalid),
            "theta": np.concatenate([e["theta"] for e in parts]),
            "keep": np.concatenate([e["keep"] for e in parts]),
            "source": np.repeat(np.arange(len(parts)), [len(e["dmg"]) for e in parts]),
            "channels": parts[0]["channels"], "params": parts[0]["params"]}


def evaluate(ens, k, warp, cycles):
    T = int(ens["nvalid"][k])
    xs = ens["grid"][:T]
    ys = ens["dmg"][k][:, :T]
    xq = np.asarray(cycles, float) * warp
    out = np.stack([np.interp(xq, xs, y) for y in ys])
    return out, bool(xq.max() <= xs[-1])

# Claude used for post-processing
# --------------------------------------------------------------------------
# diagnostics -- run this once and put the numbers in the chapter
# --------------------------------------------------------------------------
def mode_magnitudes(ens, hf_dmg, level=10.0):
    """Report LF vs HF mode magnitudes at a matched damage level.

    This is a plausibility read-out, NOT a validation of MC_MODE_ORDER: permuting
    the labels permutes both sides, so a ranking comparison can never detect a
    permutation error. The order comes from the simulation script's docstring and
    that is the only authority for it.
    """
    chans = ens["channels"]
    med = []
    for k in range(len(ens["dmg"])):
        d = ens["dmg"][k][:, :int(ens["nvalid"][k])]
        j = np.flatnonzero(d[0] >= level)
        if j.size:
            med.append(d[:, j[0]])
    med = np.median(np.array(med), axis=0)
    j = int(np.argmin(np.abs(hf_dmg[:, 0] - level)))
    print(f"mode magnitudes at {level:.0f} % capacity loss "
          f"({', '.join(chans[1:])})")
    print(f"   low  fidelity : {np.round(med[1:], 2)}")
    print(f"   high fidelity : {np.round(hf_dmg[j, 1:], 2)}")


def report(ens, eol_level=20.0):
    """Lifetime spread and knee content of the ensemble (damage-space level)."""
    life, knee = [], []
    for k in range(len(ens["dmg"])):
        n = int(ens["nvalid"][k])
        x, d = ens["grid"][:n], ens["dmg"][k][0, :n]
        j = np.flatnonzero(d >= eol_level)
        if j.size:
            life.append(x[j[0]])
        if n >= 30:
            e = np.polyfit(x[:n // 3], d[:n // 3], 1)[0]
            l = np.polyfit(x[-n // 3:], d[-n // 3:], 1)[0]
            knee.append(l / max(e, 1e-9))
    life, knee = np.array(life), np.array(knee)
    print(f"ensemble: {len(ens['dmg'])} usable runs")
    print(f"  simulated life to {100-eol_level:.0f} % SOH (cycles): "
          f"p5={np.percentile(life,5):.0f} p50={np.percentile(life,50):.0f} "
          f"p95={np.percentile(life,95):.0f}")
    print(f"  knee ratio (late/early fade rate): "
          f"p25={np.percentile(knee,25):.2f} p50={np.percentile(knee,50):.2f} "
          f"p95={np.percentile(knee,95):.2f}   frac>1.5 = {(knee>1.5).mean():.2f}")


if __name__=="__main__":

    data = load("monte_carlo_modes_results.npz")
    LAB = ["SOH [\%]", "LLI [\%]", "LAM$_p$ [\%]","LAM$_n$ [\%]"]
    

    import matplotlib.pyplot as plt
    import scienceplots

    plt.style.use(["science"])
    plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14,
                        "ytick.labelsize": 14, "legend.fontsize": 8})

    color = ["k", "C1", "C2", "C0"]
    names = ["SOH", "LLI", "LAM_p", "LAM_n"]

    data["dmg"][:, 0,:] = 100 - data["dmg"][:, 0,:]

    grid = data["grid"]
    for d, lab in enumerate(LAB):
        plt.figure(figsize=(4.3, 3.3))
        ax = plt.gca()
        ax.plot(grid, np.transpose(data["dmg"][:, d,:]), color[d], lw=1.4, alpha=0.05)
        ax.set_xlabel("Cycles"); ax.set_ylabel(lab)
        plt.tight_layout()
        plt.savefig("mc_"+names[d]+".pdf")
    plt.show()