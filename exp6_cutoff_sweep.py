import time
import numpy as np
import matplotlib.pyplot as plt

from utils import data, gp, mc, mf

CUTS = [60, 100, 150, 200, 250, 300, 350, 400, 450, 500]
ABL_CUTS = [200, 300, 400, 500]
EOL_DMG = 20.0
CHANNELS = ["SOH", "LLI", "LAM_p", "LAM_n"]

D = data.load()
x_hf, d_hf = mf.to_damage(D["pinn"], CHANNELS)
#ens = mc.load_combined(channels=CHANNELS)#mc.load(channels=CHANNELS)
ens = mc.load(path=mc.NPZ_MODES, channels=CHANNELS, factor=1.)  # warp is calibrated (WARPS), so no fixed stretch
grid = np.linspace(0.0, x_hf.max(), 300)
truth = np.interp(grid, x_hf, d_hf[:, 0])
true_eol = mf.crossing(grid, truth, EOL_DMG)

WARPS = np.geomspace(0.15, 1.0, 40)
NOISE = 0.25
TEMPER = 0.3
DISC_ELL = 700.0
LIK_CHANNELS = (0, 3)

def best_member(cutoff, channels=(0, 1, 2, 3), thin=4):
    """Retrieval of the memberthe single (member, warp)whose curve best fits the HF data on [0, cutoff]."""
    tr = x_hf <= cutoff
    xt, yt = x_hf[tr][::thin], d_hf[tr][::thin]
    ens_cor = ens.copy()
    #ens_cor["grid"] /= 2.8
    best = (np.inf, None, None)
    for k in range(len(ens_cor["dmg"])):
        for w in [1.]:
            f, covers = mc.evaluate(ens_cor, k, w, xt)
            if not covers:
                continue
            sse = sum(np.mean((yt[:, c] - f[c]) ** 2) for c in channels)
            if sse < best[0]:
                best = (sse, k, w)
    _, k, w = best
    fg, _ = mc.evaluate(ens_cor, k, w, grid)
    return fg[0]


def one(cutoff, **kw):
    cal = {"noise": NOISE, "warps": WARPS, "temper": TEMPER, "disc_ell": DISC_ELL,
           "channels": LIK_CHANNELS, **kw}
    post = mf.calibrate(x_hf, d_hf, ens, cutoff, **cal)
    mu, sd = mf.predict(post, grid)
    s, w = mf.eol_distribution(post, grid, EOL_DMG)
    q05, q50, q95 = mf.weighted_quantile(s, w, [0.05, 0.5, 0.95])
    after = grid > cutoff
    return {"cut": cutoff, "q05": q05, "q50": q50, "q95": q95,
            "rmse": float(np.sqrt(np.mean((mu[0][after] - truth[after]) ** 2))),
            "warp": float(np.average(post["warp"], weights=post["w"])),
            "ess": post["ess"],
            "cover": bool(q05 <= true_eol <= q95),
            "mu": mu[0], "sd": sd[0]}


# ---------------------------------------------------------------- main sweep
print(f"true EOL@80 % = {true_eol:.0f} cycles\n")
print(f"{'cutoff':>6} {'ESS':>7} {'warp':>5} {'EOL':>6} {'err':>6} {'RUL err %':>10} "
      f"{'90 % interval':>16} {'width':>6} {'cov':>4} {'RMSE':>6} {'SF EOL':>7} {'BM EOL':>7}")
rows, sf_eol, bm_eol = [], [], []
for cut in CUTS:
    t0 = time.time()
    r = one(cut)
    tr = x_hf <= cut
    e_sf = mf.crossing(grid, gp.predict_map(
        gp.fit_map(x_hf[tr], d_hf[tr, 0]), grid)[0], EOL_DMG)
    sf_eol.append(e_sf)
    e_bm = mf.crossing(grid, best_member(cut), EOL_DMG)
    bm_eol.append(e_bm)
    rows.append(r)
    rul_err = 100 * (r["q50"] - true_eol) / (true_eol - cut)
    print(f"{cut:6d} {r['ess']:7.0f} {r['warp']:5.2f} {r['q50']:6.0f} "
          f"{r['q50']-true_eol:+6.0f} {rul_err:+9.0f}% "
          f"[{r['q05']:5.0f},{r['q95']:5.0f}] {r['q95']-r['q05']:6.0f} "
          f"{'yes' if r['cover'] else 'no':>4} {r['rmse']:6.2f} "
          f"{('%.0f' % e_sf) if np.isfinite(e_sf) else 'never':>7} "
          f"{('%.0f' % e_bm) if np.isfinite(e_bm) else 'never':>7} "
          f"  ({time.time()-t0:.0f}s)")

cov = [r["cover"] for r in rows]
first = next((c for c, k in zip(CUTS, cov) if k and all(cov[CUTS.index(c):])), None)
# print(f"\nfirst cutoff from which the 90 % interval covers the truth and keeps "
#       f"covering it: {first} cycles "
#       f"({100*first/true_eol:.0f} % of life, RUL still to run = {true_eol-first:.0f})")

# ---------------------------------------------------------------- figure 1
q50 = np.array([r["q50"] for r in rows])
q05 = np.array([r["q05"] for r in rows])
q95 = np.array([r["q95"] for r in rows])

import scienceplots  # noqa: F401

plt.style.use(["science"])
plt.rcParams.update({
    "axes.grid": False,
    "font.size": 9,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 7.5,
})

fig, ax = plt.subplots(figsize=(6.0, 4.2))

a = ax
a.fill_between(CUTS, q05, q95, color="#00d624", alpha=.18)
a.plot(CUTS, q50, "o-", color="#00d624", lw=2, ms=5, label="MF EOL")
a.plot(CUTS, [e if np.isfinite(e) else np.nan for e in bm_eol], "^--",
       color="#D000FF", lw=1.5, ms=5, label="Best LF member")
a.axhline(true_eol, color="k", lw=1.6, label=f"True EOL = {true_eol:.0f}")
a.plot(CUTS, CUTS, color="0.6", ls=":", lw=1)
a.text(CUTS[-1], CUTS[-1] + 15, "Cut-off", fontsize=8, color="0.5", ha="right")
a.set_xlabel("Training cut-off (Cycles)"); a.set_ylabel("Predicted EOL (Cycles)")
a.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"result_figures/exp6_cutoff.pdf")
plt.show()

# b = ax[1]
# rul_err = 100 * np.abs(q50 - true_eol) / (true_eol - np.array(CUTS))
# b.plot(CUTS, rul_err, "o-", color="#00d624", lw=2, ms=5, label="|RUL error|")
# b.axhline(20, color="0.5", ls="--", lw=1)
# b.text(CUTS[0], 21, "20 % of remaining life", fontsize=8, color="0.5")
# b.set_xlabel("training cutoff (cycles)"); b.set_ylabel("|RUL error| (% of true RUL)")
# b.set_title("Accuracy"); b.grid(alpha=.25); b.legend(fontsize=8)

# c = ax[2]
# c.plot(CUTS, q95 - q05, "o-", color="#5b8c5a", lw=2, ms=5, label="90 % interval width")
# for j, r in enumerate(rows):
#     c.plot(CUTS[j], (q95 - q05)[j], "o", ms=9, mfc="none",
#            mec="k" if r["cover"] else "#c00", mew=1.4)
# c.plot([], [], "o", ms=9, mfc="none", mec="k", label="covers truth")
# c.plot([], [], "o", ms=9, mfc="none", mec="#c00", label="misses truth")
# c.set_xlabel("training cutoff (cycles)"); c.set_ylabel("cycles")
# c.set_title("Sharpness and calibration"); c.grid(alpha=.25); c.legend(fontsize=8)

# fig.tight_layout()
# plt.show()

# ---------------------------------------------------------------- figure 2
# print(f"\nablation (median EOL [90 % interval]); true = {true_eol:.0f}")
# variants = [("joint, rho fixed  (default)", {}, "#d1495b"),
#             ("joint, rho free", dict(scale_sd=0.20), "#e8a33d"),
#             ("SOH channel only", dict(channels=(0,)), "#1d4e89"),
#             ("mode channels only", dict(channels=(1, 2, 3)), "#5b8c5a")]
# fig2, ax2 = plt.subplots(figsize=(7.5, 5))
# for name, kw, col in variants:
#     med, lo, hi = [], [], []
#     for cut in ABL_CUTS:
#         r = one(cut, **kw)
#         med.append(r["q50"]); lo.append(r["q05"]); hi.append(r["q95"])
#     print(f"  {name:28} " + "  ".join(
#         f"{m:4.0f}[{l:.0f},{h:.0f}]" for m, l, h in zip(med, lo, hi)))
#     ax2.plot(ABL_CUTS, med, "o-", color=col, lw=1.8, ms=5, label=name)
#     ax2.fill_between(ABL_CUTS, lo, hi, color=col, alpha=.10)
# print("  " + " " * 28 + "  ".join(f"{c:^14d}" for c in ABL_CUTS))
# ax2.axhline(true_eol, color="k", lw=1.6, label=f"true EOL = {true_eol:.0f}")
# ax2.set_xlabel("training cutoff (cycles)"); ax2.set_ylabel("predicted EOL (cycles)")
# ax2.set_title("What the calibration is allowed to move matters more than the kernel")
# ax2.grid(alpha=.25); ax2.legend(fontsize=8, loc="lower right")
# fig2.tight_layout()
# plt.show()
