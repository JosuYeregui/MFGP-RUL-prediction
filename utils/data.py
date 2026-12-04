"""Data loading for the RUL/GP experiments.

Loads the sparse experimental `baseline` and the dense `PINN` degradation-mode
sets from the pickle. The baseline is always the reference (its SOH/mode values
are the ground truth every experiment is scored against).
"""
import os
import pickle
import numpy as np

PKL_PATH = os.path.join(os.path.dirname(__file__), "DegradationModes.pkl")

CHANNELS = ["SOH", "LLI", "LAM_p", "LAM_n"]   # fixed column order for the GPs
CUTOFF = 300                                  # "I am here in life": train <= cutoff


def load(path=PKL_PATH, filter_pinn=True, max_cycle=None):
    """Return {'baseline': {...}, 'pinn': {...}}, each with cycles + CHANNELS.

    max_cycle: if given, drop any points with cycles > max_cycle. Default None
    keeps every point.
    """
    with open(path, "rb") as f:
        raw = pickle.load(f)

    def pack(d):
        return {k: np.asarray(d[k], float) for k in ["cycles"] + CHANNELS}

    baseline, pinn = pack(raw["Baseline"]), pack(raw["PINN"])

    if filter_pinn:
        # drop physically-impossible single-sample PINN spikes (isolated
        # numerical artifacts with clean neighbours: SOH out of [60,101],
        # modes negative or absurdly large).
        ok = (pinn["SOH"] >= 60) & (pinn["SOH"] <= 101)
        for m in ["LLI", "LAM_p", "LAM_n"]:
            ok &= (pinn[m] >= -1.0) & (pinn[m] <= 60.0)
        pinn = {k: v[ok] for k, v in pinn.items()}

    if max_cycle is not None:
        baseline = {k: v[baseline["cycles"] <= max_cycle] for k, v in baseline.items()}
        pinn = {k: v[pinn["cycles"] <= max_cycle] for k, v in pinn.items()}

    return {"baseline": baseline, "pinn": pinn}


def split(ds, cutoff=CUTOFF):
    """Boolean (train, val) masks: train up to cutoff, validate after."""
    tr = ds["cycles"] <= cutoff
    return tr, ~tr

if __name__ == "__main__":
    data = load(max_cycle=911, filter_pinn=False)
    print("Baseline:", {k: v.shape for k, v in data["baseline"].items()})
    print("PINN:", {k: v.shape for k, v in data["pinn"].items()})

    print(data["pinn"]["SOH"][-1])

    #Calculate the mean absolute deviation of the PINN SOH from the baseline SOH
    baseline_cycles = data["baseline"]["cycles"]
    pinn_cycles = data["pinn"]["cycles"]

    import matplotlib.pyplot as plt
    import scienceplots

    plt.style.use(["science"])
    plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 8})

    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.plot(baseline_cycles, data["baseline"]["LAM_n"], color="C0", marker="s", markersize=5, linestyle="None")
    ax.plot(pinn_cycles, data["pinn"]["LAM_n"], color="C0", linestyle="--")
    ax.plot(baseline_cycles, data["baseline"]["LAM_p"], color="C2", marker="s", markersize=5, linestyle="None")
    ax.plot(pinn_cycles, data["pinn"]["LAM_p"], color="C2", linestyle="--")
    ax.plot(baseline_cycles, data["baseline"]["LLI"], color="C1", marker="s", markersize=5, linestyle="None")
    ax.plot(pinn_cycles, data["pinn"]["LLI"], color="C1", linestyle="--")
    ax.set_xlabel("Cycles")
    ax.set_ylabel("Mode Value [\%]")

    from matplotlib.lines import Line2D
    mode_handles = [
        Line2D([], [], color="C0", label="LAM_n"),
        Line2D([], [], color="C2", label="LAM_p"),
        Line2D([], [], color="C1", label="LLI"),
    ]
    style_handles = [
        Line2D([], [], color="k", marker="s", markersize=5, linestyle="None", label="Baseline"),
        Line2D([], [], color="k", linestyle="--", label="PINN"),
    ]
    mode_legend = ax.legend(handles=mode_handles, frameon=False, loc="best")
    ax.add_artist(mode_legend)
    ax.legend(handles=style_handles, frameon=False, loc="lower right")
    ax.set_ylim(0, 25)
    fig.tight_layout()
    plt.savefig("result_figures/mode_data.pdf")
    plt.show()

    # Plot for the SOH
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(baseline_cycles, data["baseline"]["SOH"], color="k", marker="s", markersize=5, linestyle="None", label="Baseline")
    ax.plot(pinn_cycles, data["pinn"]["SOH"], color="k", linestyle="--", label="PINN")
    ax.set_xlabel("Cycles")
    ax.set_ylabel("SOH [\%]")
    ax.legend(frameon=False, loc="best")
    ax.set_ylim(75, 101)
    fig.tight_layout()
    plt.savefig("result_figures/soh_data.pdf")
    plt.show()