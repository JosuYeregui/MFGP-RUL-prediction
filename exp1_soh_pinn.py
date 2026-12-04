import numpy as np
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

EOL_DMG = 20.0  
CUT=300

ds_l = data.load()
ref = ds_l["baseline"]
ds = ds_l["pinn"]
tr, va = data.split(ds, cutoff=CUT)
tr_ref, va_ref = data.split(ref, cutoff=CUT)

model = gp.fit_single(ds["cycles"][tr], ds["SOH"][tr])
mean, std = gp.predict_single(model, ref["cycles"][va_ref])
print("SOH-only (pinn)  RMSE=%.2f  width=%.2f  cover=%.2f"
      % gp.metrics(ref["SOH"][va_ref], mean, std))

# figure
grid = np.linspace(0, ds["cycles"].max(), 300)
gm, gs = gp.predict_single(model, grid)
plt.figure(figsize=(4.3, 3.3))
plt.plot(grid, gm, "#1d4e89", lw=1.4, label="GP mean")
plt.fill_between(grid, gm - 1.96 * gs, gm + 1.96 * gs, color="#1d4e89", alpha=0.15,
                 label="95 \% band")
plt.scatter(ds["cycles"][tr], ds["SOH"][tr], s=14, color="k", zorder=5, label="Train")
plt.scatter(ref["cycles"][va_ref], ref["SOH"][va_ref], s=32, facecolors="none",
            edgecolors="k", linewidths=1.0, zorder=6, label="Future truth")
plt.axvline(data.CUTOFF, color="gray", ls="--", lw=0.8)
plt.text(CUT + 8, 101, "Cut-off", fontsize=7.5, color="gray")
plt.axhline(100 - EOL_DMG, color="gray", ls=":", lw=0.8)
plt.text(600, 100 - EOL_DMG + .6, "EOL 80 \%", fontsize=7.5, color="gray")
plt.xlabel("Cycles"); plt.ylabel("SOH [\%]")
plt.legend(loc="upper left")
plt.tight_layout(); plt.savefig("result_figures/exp1_soh_pinn.pdf")
plt.show()