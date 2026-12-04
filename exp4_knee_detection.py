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

CUT = 300
MODES = ["LLI", "LAM_p", "LAM_n"]
EOL = 80.0

D = data.load(); p, b = D["pinn"], D["baseline"]
grid = np.linspace(0, p["cycles"].max(), 400)
truth = np.interp(grid, p["cycles"], p["SOH"])
tr = p["cycles"] <= CUT

# A - single-fidelity SOH GP (cycles -> SOH), local aging window.
# linear kernel so it extrapolates the trend (a stationary GP would revert to
# the mean over this horizon - even more optimistic).
muA, sA = gp.predict_map(gp.fit_map(p["cycles"][tr], p["SOH"][tr]), grid)

# modes -> SOH GP map (linear kernel), trained on the training window
gmap = gp.fit_map(np.column_stack([p[m][tr] for m in MODES]), p["SOH"][tr])

# B - map on TRUE future PINN modes
Xtrue = np.column_stack([np.interp(grid, p["cycles"], p[m]) for m in MODES])
muB, sB = gp.predict_map(gmap, Xtrue)

# metrics
knee = grid > 300
eol = lambda soh: grid[np.where(soh <= EOL)[0][0]] if np.any(soh <= EOL) else np.nan
true_eol = eol(truth)
print(f"cutoff={CUT}   true EOL@{EOL:.0f}% = cycle {true_eol:.0f}   true RUL = {true_eol-CUT:.0f} cyc")
print(f"{'forecast':26} {'knee RMSE':>10} {'pred EOL':>9} {'RUL error':>10}")
for name, mu in [("A single-fidelity SOH", muA),
                 ("B future modes (PINN)", muB)]:
    e = eol(mu); rmse = np.sqrt(np.mean((mu[knee] - truth[knee]) ** 2))
    print(f"{name:26} {rmse:10.2f} {e:9.0f} {e-true_eol:+10.0f}")

# figure
plt.figure(figsize=(6.0, 4.2))
#plt.plot(grid, truth, "k", lw=2.2, label="PINN reality (knee)")
plt.scatter(b["cycles"], b["SOH"], s=28, color="k", zorder=6, label="Experimental baseline")
plt.plot(grid, muA, "#1d4e89", lw=1.8, label="Single-channel GP (cycles)")
plt.fill_between(grid, muA - 1.96 * sA, muA + 1.96 * sA, color="#1d4e89", alpha=0.10)
plt.plot(grid, muB, "#00d624", lw=2.0, ls="-", label="Future PINN modes GP")
plt.fill_between(grid, muB - 1.96 * sB, muB + 1.96 * sB, color="#00d624", alpha=0.15)
plt.axvline(CUT, color="gray", ls="--", lw=0.8)
plt.text(CUT + 8, 100.5, "Cut-off", fontsize=7.5, color="gray")
plt.axhline(100 - 20, color="gray", ls=":", lw=0.8)
plt.text(400, 100 - 20 + .6, "EOL 80 \%", fontsize=7.5, color="gray")
plt.xlabel("Cycles"); plt.ylabel("SOH [\%]"); plt.ylim(70, 102)
plt.legend(loc="lower left"); plt.tight_layout()
plt.savefig("result_figures/exp4_knee_detection.pdf")
plt.show()

plt.figure(figsize=(4.3, 3.3))
#plt.plot(grid, truth, "k", lw=2.2, label="PINN reality (knee)")
plt.scatter(p["LLI"], p["SOH"], s=20, color="C1", zorder=6, label="LLI")
plt.scatter(p["LAM_p"], p["SOH"], s=20, color="C2", zorder=6, label="LAM_p")
plt.scatter(p["LAM_n"], p["SOH"], s=20, color="C0", zorder=6, label="LAM_n")
plt.xlabel("Modes [\%]"); plt.ylabel("SOH [\%]")
plt.legend(loc="lower left"); plt.tight_layout()
plt.savefig("result_figures/modes_to_SOH.pdf")
plt.show()