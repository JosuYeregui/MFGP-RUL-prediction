import numpy as np
# import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from utils import data, gp

plt.style.use(["science"])
plt.rcParams.update({
    "axes.grid": False,
    "font.size": 9,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 7.5,
})

D = data.load()
train, ref = D["pinn"], D["baseline"]
NAME, FILE = "PINN", "exp3_soh_modes_pinn.png"
LAB = {"SOH": "SOH [\%]", "LLI": "LLI [\%]", "LAM_p": "LAM$_p$ [\%]", "LAM_n": "LAM$_n$ [\%]"}

tr, _ = data.split(train)
_, va = data.split(ref)
val = ref["cycles"][va]
Y = np.column_stack([train[c][tr] for c in data.CHANNELS])

# dense PINN: thin for speed and put a smoothness prior on the shared lengthscale
# so the fit can't collapse onto the PINN's high-frequency reconstruction wiggle.
REG = dict(max_train=40, lengthscale_prior=(5.0, 2.0), fix_base_variance=True)
fits = {c: gp.fit_coreg(train["cycles"][tr], Y, coupled=c, **REG) for c in (False, True)}

print(f"SOH+modes ({NAME})   RMSE / width / coverage  vs baseline reference")
print(f"{'channel':7} {'independent':>22} {'coupled':>22}")
for d, ch in enumerate(data.CHANNELS):
    out = []
    for coupled in (False, True):
        mean, std = gp.predict_coreg(fits[coupled], d, val)
        out.append(gp.metrics(ref[ch][va], mean, std))
    print(f"{ch:7}  {out[0][0]:6.2f}/{out[0][1]:5.1f}/{out[0][2]:4.2f}   "
          f"   {out[1][0]:6.2f}/{out[1][1]:5.1f}/{out[1][2]:4.2f}")

# figure: one independent figure per channel, coupled vs independent (both with 95% bands)
grid = np.linspace(0, ref["cycles"].max(), 300)
for d, ch in enumerate(data.CHANNELS):
    gm, gs = gp.predict_coreg(fits[True], d, grid)
    im, istd = gp.predict_coreg(fits[False], d, grid)
    plt.figure(figsize=(4.3, 3.3))
    ax = plt.gca()
    ax.plot(grid, gm, "#1d4e89", lw=1.4, label="Coupled mean")
    ax.fill_between(grid, gm - 1.96 * gs, gm + 1.96 * gs, color="#1d4e89", alpha=0.15,)
    ax.plot(grid, im, "#2ffbe0", lw=1.4, ls="--", label="Ind. mean")
    ax.fill_between(grid, im - 1.96 * istd, im + 1.96 * istd, color="#2ffbe0", alpha=0.15,)
    ax.scatter(train["cycles"][tr], train[ch][tr], s=14, color="k", zorder=5, label="Train")
    ax.scatter(val, ref[ch][va], s=32, facecolors="none", edgecolors="k",
               linewidths=1.0, zorder=6, label="Future truth")
    ax.axvline(data.CUTOFF, color="gray", ls="--", lw=0.8)
    ax.text(data.CUTOFF + 8, 0.96, "Cut-off", transform=ax.get_xaxis_transform(),
            fontsize=7.5, color="gray")
    ax.set_xlabel("Cycles"); ax.set_ylabel(LAB[ch])
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f"result_figures/exp3_soh_modes_pinn_{ch}.pdf")
plt.show()