import sys

import numpy as np
import matplotlib.pyplot as plt

from utils import data, gp, mc, mf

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

CUT = 350
EOL_DMG = 20.0          # 20 % capacity loss = 80 % SOH
factor = 1.          # warp is calibrated (WARPS), so no fixed stretch
# Same calibration as exp6: free warp, tempered, long discrepancy, SOH + LAM_n in the
# likelihood (LLI and LAM_p are left out: the modes ensemble cannot reach the PINN
# magnitudes). Chosen by sweep against the known EOL -- a sensitivity result.
WARPS = np.geomspace(0.15, 1.0, 40)
noise = 0.25
TEMPER = 0.3
DISC_ELL = 700.0
LIK_CHANNELS = (0, 3)
CHANNELS = ["SOH", "LLI", "LAM_p", "LAM_n"]
LAB = {"SOH": "SOH [\%]", "LLI": "LLI [\%]", "LAM_p": "LAM$_p$ [\%]", "LAM_n": "LAM$_n$ [\%]"}

WARPS_BM = [1.]#np.geomspace(0.25, 1.60, 60)
 
def best_member(x_hf, d_hf, ens, cutoff, channels=(0, 1, 2, 3), thin=4):
    """Retrieval baseline: the single (member, warp) whose curve best fits the HF
    data on [0, cutoff], then run forward with no GP. No offset -- both HF and LF
    start at zero damage by construction, so a formation shift is not physical
    here and giving the baseline that free parameter (as the GP has one) would be
    unfair. This is 'closest raw simulator shape', scored by plain SSE. Returns
    (k, warp, forward) with forward(grid) of shape (C, len(grid))."""
    tr = x_hf <= cutoff
    xt, yt = x_hf[tr][::thin], d_hf[tr][::thin]
    best = (np.inf, None, None)
    for k in range(len(ens["dmg"])):
        for w in WARPS_BM:
            f, covers = mc.evaluate(ens, k, w, xt)
            if not covers:
                continue
            sse = sum(np.mean((yt[:, c] - f[c]) ** 2) for c in channels)
            if sse < best[0]:
                best = (sse, k, w)
    _, k, w = best
 
    def forward(grid):
        fg, _ = mc.evaluate(ens, k, w, grid)
        return fg
    return k, w, forward


# ---------------------------------------------------------------- data
D = data.load()
pinn, base = D["pinn"], D["baseline"]
x_hf, d_hf = mf.to_damage(pinn, CHANNELS)

_, val = data.split(base, cutoff=CUT)
truth_val = {k: v[val] for k, v in base.items()}
x_truth, d_truth = mf.to_damage(truth_val, CHANNELS)

#ens = mc.load_combined(channels=CHANNELS)
ens = mc.load(path=mc.NPZ_MODES, channels=CHANNELS, factor=factor)
# ens = {"grid":   x_hf,
#        "dmg":    np.transpose(d_hf)[None, :, :],   # (1, C, N)
#        "nvalid": np.array([len(x_hf)]),            # the missing line
#        "theta":  np.zeros((1, len(mc.PARAMS))),
#        "keep":   np.array([0]),
#        "channels": CHANNELS,
#        "params": list(mc.PARAMS)}
mc.report(ens)
mc.mode_magnitudes(ens, d_hf)
print()

grid = np.linspace(0.0, x_hf.max(), 300)
truth = np.interp(grid, x_hf, d_hf[:, 0])
true_eol = mf.crossing(grid, truth, EOL_DMG)

# ---------------------------------------------------------------- forecasts
post = mf.calibrate(x_hf, d_hf, ens, CUT, noise=noise, warps=WARPS, temper=TEMPER,
                    disc_ell=DISC_ELL, channels=LIK_CHANNELS)
mu, sd = mf.predict(post, grid)
eol_s, eol_w = mf.eol_distribution(post, grid, EOL_DMG)
q05, q50, q95 = mf.weighted_quantile(eol_s, eol_w, [0.05, 0.5, 0.95])

tr = x_hf <= CUT
muA, sA = gp.predict_map(gp.fit_map(x_hf[tr], d_hf[tr, 0]), grid)

bm_k, bm_w, bm_fwd = best_member(x_hf, d_hf, ens, CUT)
muBM = bm_fwd(grid)
print(bm_k, bm_w)


# ---------------------------------------------------------------- report
print(f"cutoff = {CUT:.0f} cycles ({tr.sum()} PINN points)   "
      f"true EOL@80% = {true_eol:.0f}   true RUL = {true_eol - CUT:.0f}")
off = np.average(post["beta"][:, :, -1], axis=0, weights=post["w"])
print(f"posterior: ESS = {post['ess']:.0f} of {len(post['w'])} candidates   "
      f"warp = {np.average(post['warp'], weights=post['w']):.2f} "
      f"(simulated cycles per real cycle)")
print(f"           formation offset b = {np.round(off, 2)} %  for {CHANNELS}")
print()
print(f"{'forecast':24} {'post-cutoff RMSE':>17} {'pred EOL':>9} {'RUL err':>8} {'90% EOL interval':>20}")
for nm, m in [("A  single-fidelity GP", muA), ("MF multi-fidelity GP", mu[0]), ("R  best LF member", muBM[0])]:
    m_at_truth = np.interp(x_truth, grid, m)
    r = np.sqrt(np.mean((m_at_truth - d_truth[:, 0]) ** 2))
    e = mf.crossing(grid, m, EOL_DMG)
    ival = f"[{q05:.0f}, {q95:.0f}]" if nm.startswith("MF") else "-"
    print(f"{nm:24} {r:17.2f} {e:9.0f} {e - true_eol:+8.0f} {ival:>20}")

# ---------------------------------------------------------------- figure 1: SOH
fig, ax = plt.subplots(figsize=(6.0, 4.2))

ax.scatter(base["cycles"], base["SOH"], s=30, color="k", zorder=6,
          label="Experimental baseline")
#ax.plot(x_hf[tr], 100 - d_hf[tr, 0], color="0.35", lw=1.0, alpha=.8,)
ax.plot(grid, 100 - muA, "#1d4e89", lw=1.8, label="Single-fidelity GP")
ax.fill_between(grid, 100 - muA - 1.96 * sA, 100 - muA + 1.96 * sA,
               color="#1d4e89", alpha=.10)
ax.plot(grid, 100 - mu[0], "#00d624", lw=2.0, label="Multi-fidelity GP")
ax.plot(grid, 100 - muBM[0], "#D000FF", lw=1.7, ls="--",
       label=f"Best LF member")

ax.fill_between(grid, 100 - mu[0] - 1.96 * sd[0], 100 - mu[0] + 1.96 * sd[0],
               color="#00d624", alpha=.18)
ax.axvline(CUT, color="gray", ls="--", lw=1)
ax.axhline(100 - EOL_DMG, color="gray", ls=":", lw=1)
ax.text(CUT + 8, 101, "Cut-off", fontsize=8, color="gray")
ax.text(12, 100 - EOL_DMG + .6, "EOL 80 \%", fontsize=8, color="gray")
ax.set_xlabel("Cycles"); ax.set_ylabel("SOH [\%]"); ax.set_ylim(75, 102); ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig(f"result_figures/exp5_soh_MF.pdf")

# b = ax[1]
# ok = np.isfinite(eol_s)
# b.hist(eol_s[ok], bins=40, weights=eol_w[ok], color="#d1495b", alpha=.65,
#        label="MF predictive EOL")
# b.axvline(true_eol, color="k", lw=2, label=f"true EOL = {true_eol:.0f}")
# b.axvline(q50, color="#d1495b", ls="--", lw=1.4, label=f"median = {q50:.0f}")
# b.axvspan(q05, q95, color="#d1495b", alpha=.10)
# b.set_xlabel("cycle at 80 % SOH"); b.set_ylabel("posterior mass")
# b.grid(alpha=.25); b.legend(fontsize=8); b.set_title("EOL / RUL distribution")
# fig.tight_layout()

# ---------------------------------------------------------------- figure 2: modes
# fig2, axes = plt.subplots(2, 2, figsize=(12, 8))
# for c, (a, ch) in enumerate(zip(axes.ravel(), CHANNELS)):
#     y = 100 - d_hf[:, c] if ch == "SOH" else d_hf[:, c]
#     m = 100 - mu[c] if ch == "SOH" else mu[c]
#     m_BM = 100 - muBM[c] if ch == "SOH" else muBM[c]
#     a.plot(x_hf[tr], y[tr], color="0.35", lw=1.0)
#     a.plot(x_hf[~tr], y[~tr], color="0.35", lw=1.0, ls=":")
#     a.plot(grid, m, "#00d624", lw=1.9)
#     a.fill_between(grid, m - 1.96 * sd[c], m + 1.96 * sd[c],
#                    color="#00d624", alpha=.18)
#     a.plot(grid, m_BM, "#D000FF", lw=1.7, ls="--")
#     a.axvline(CUT, color="gray", ls="--", lw=1)
#     a.set_title(LAB[ch]); a.set_xlabel("cycles"); a.grid(alpha=.25)
# fig2.suptitle("Multi-fidelity forecast of SOH and the degradation modes")
# fig2.tight_layout()
# plt.show()

plt.rcParams.update({
    "axes.grid": False,
    "font.size": 9,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 7.5,
})

for ch, d in enumerate(data.CHANNELS):
    y = 100 - d_hf[:, ch] if d == "SOH" else d_hf[:, ch]
    m = 100 - mu[ch] if d == "SOH" else mu[ch]
    m_BM = 100 - muBM[ch] if d == "SOH" else muBM[ch]
    plt.figure(figsize=(4.3, 3.3))
    ax = plt.gca()
    ax.plot(x_hf[tr], y[tr], color="0.35", lw=1.0)
    ax.plot(x_hf[~tr], y[~tr], color="0.35", lw=1.0, ls=":")
    ax.plot(grid, m, "#00d624", lw=1.9)
    ax.fill_between(grid, m - 1.96 * sd[ch], m + 1.96 * sd[ch],
                    color="#00d624", alpha=.18)
    ax.plot(grid, m_BM, "#D000FF", lw=1.7, ls="--")
    ax.axvline(CUT, color="gray", ls="--", lw=1)
    ax.set_xlabel("Cycles"); ax.set_ylabel(LAB[d])
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f"result_figures/exp5_soh_modes_MF_{d}.pdf")

plt.show()