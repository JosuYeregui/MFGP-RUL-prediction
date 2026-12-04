import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, DotProduct
from sklearn.preprocessing import StandardScaler

from lf_simulations import generate_lf_data
from hf_data import load_hf_data

EOL_THRESHOLD  = 0.60
N_LF_TRAIN     = 1200
SUBSAMPLE_SEED = 7

_STATE = slice(1, 4)   # LAMn, LAMp, LLI  (3-D)
_FULL  = slice(0, 4)   # t, LAMn, LAMp, LLI  (4-D)


def _subsample_lf(trajs, n_points=N_LF_TRAIN, seed=SUBSAMPLE_SEED):
    X4 = np.vstack([tr[:, _FULL] for tr in trajs])
    y  = np.concatenate([tr[:, 4] for tr in trajs])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X4), size=min(n_points, len(X4)), replace=False)
    return X4[idx], y[idx]


def _make_scalers(lf_trajs):
    X4_all = np.vstack([tr[:, _FULL] for tr in lf_trajs])
    sc3 = StandardScaler().fit(X4_all[:, _STATE])
    sc4 = StandardScaler().fit(X4_all)
    sc1 = StandardScaler().fit(X4_all[:, 0:1])
    return sc3, sc4, sc1


def _find_closest_lf(trajs, hf_obs):
    n   = len(hf_obs)
    ref = hf_obs[:, 1:]
    std = ref.std(axis=0) + 1e-10
    best_i, best_err = 0, np.inf
    for i, tr in enumerate(trajs):
        err = np.mean(((tr[:n, 1:] - ref) / std) ** 2)
        if err < best_err:
            best_err, best_i = err, i
    return trajs[best_i]


def _lf_kernel():
    return DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e2)) + WhiteKernel(1e-5, (1e-10, 1e-2))


def _rbf_kernel(n_features):
    return (
        C(0.1, (1e-4, 1e1))
        * RBF(np.ones(n_features), (1e-2, 1e2))
        + WhiteKernel(1e-5, (1e-10, 1e-2))
    )


def _estimate_rho(lf_gp, sc3, X_hf, y_hf):
    mu_lf = lf_gp.predict(sc3.transform(X_hf[:, _STATE]))
    rho   = float(np.dot(mu_lf, y_hf) / (np.dot(mu_lf, mu_lf) + 1e-12))
    return float(np.clip(rho, 0.5, 2.0))


def _predict_mfgp(traj, lf_gp, res_gp, sc3, sc4, rho):
    mu_lf,  s_lf  = lf_gp.predict(sc3.transform(traj[:, _STATE]), return_std=True)
    mu_res, s_res = res_gp.predict(sc4.transform(traj[:, _FULL]),  return_std=True)
    return rho * mu_lf + mu_res, np.sqrt(rho**2 * s_lf**2 + s_res**2)


def _predict_hf_state(traj, gp, sc4):
    return gp.predict(sc4.transform(traj[:, _FULL]), return_std=True)


def _predict_q_only(cycles, gp, sc1):
    return gp.predict(sc1.transform(cycles.reshape(-1, 1)), return_std=True)


def _rul(cycles, mu, last_obs_cycle, threshold=EOL_THRESHOLD):
    mask  = cycles > last_obs_cycle
    fc, fm = cycles[mask], mu[mask]
    below = np.where(fm < threshold)[0]
    return float(fc[below[0]]) if len(below) > 0 else None


def _plot(lf_trajs, hf_obs, hf_full, cycles, predictions, n_obs):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Battery RUL Prediction -- Method Comparison", fontsize=13, fontweight="bold")

    ax = axes[0]
    for tr in lf_trajs[::5]:
        ax.plot(tr[:, 0], tr[:, 4], color="silver", lw=0.5, alpha=0.4)
    ax.plot([], [], color="silver", lw=1, label="LF simulations")
    ax.plot(hf_full[:, 0], hf_full[:, 4], "k-", lw=2, label="True trajectory", zorder=4)
    ax.scatter(hf_obs[:, 0], hf_obs[:, 4], color="black", s=25, zorder=6,
               label=f"HF observations (first {n_obs} cycles)", marker="o")
    ax.axhline(EOL_THRESHOLD, color="gray", ls=":", lw=1.2,
               label=f"EOL threshold ({EOL_THRESHOLD:.0%})")
    ax.axvline(hf_obs[-1, 0], color="gray", ls="--", lw=1, label="Observation boundary")

    for mu, std, label, color, rul_cycle in predictions:
        ax.plot(cycles, mu, color=color, lw=2, label=f"{label} mean")
        ax.fill_between(cycles, mu - 2 * std, mu + 2 * std, color=color, alpha=0.12)
        if rul_cycle is not None:
            ax.axvline(rul_cycle, color=color, ls="--", lw=1.2,
                       label=f"{label} EOL: {int(rul_cycle)}")

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Relative capacity  Q")
    ax.set_ylim([0.45, 1.05])
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("Capacity fade & RUL prediction")

    ax2 = axes[1]
    for j, (col, lbl) in enumerate(zip(["tab:blue", "tab:orange", "tab:green"],
                                        ["LAMn", "LAMp", "LLI"])):
        ax2.plot(hf_full[:, 0], hf_full[:, j + 1], color=col, ls="--", lw=1.5,
                 label=f"{lbl} true")
        ax2.scatter(hf_obs[:, 0], hf_obs[:, j + 1], color=col, s=15, alpha=0.7, zorder=5)
    ax2.axvline(hf_obs[-1, 0], color="gray", ls="--", lw=1)
    ax2.set_xlabel("Cycle")
    ax2.set_ylabel("Degradation indicator (fraction)")
    ax2.legend(fontsize=8)
    ax2.set_title("Degradation indicators (HF observations + truth)")

    plt.tight_layout()
    plt.savefig("mfgp_rul_result.png", dpi=150, bbox_inches="tight")
    print("Figure saved: mfgp_rul_result.png")
    plt.show()


def _print_rul(label, rul_cycle, true_eol_cycle):
    pred_str = f"{int(rul_cycle)}" if rul_cycle is not None else "not reached"
    true_str = f"{true_eol_cycle}" if true_eol_cycle is not None else "not reached"
    err_str  = (f"{abs(int(rul_cycle) - true_eol_cycle)} cycles"
                if rul_cycle is not None and true_eol_cycle is not None else "n/a")
    print(f"  {label:<22} predicted EOL {pred_str:>4}  |  true {true_str}  |  error {err_str}")


def main():
    print("Generating LF simulation data ...")
    lf_trajs = generate_lf_data()

    print("Loading HF data ...")
    hf      = load_hf_data()
    hf_obs  = hf["observed"]
    hf_full = hf["full"]
    n_obs   = len(hf_obs)

    X_lf4, y_lf = _subsample_lf(lf_trajs)
    sc3, sc4, sc1 = _make_scalers(lf_trajs)

    y_hf    = hf_obs[:, 4]
    best_lf = _find_closest_lf(lf_trajs, hf_obs)
    cycles  = best_lf[:, 0]

    true_eol       = hf_full[hf_full[:, 4] < EOL_THRESHOLD, 0]
    true_eol_cycle = int(true_eol[0]) if len(true_eol) > 0 else None

    # --- Model 1: MFGP ---
    print(f"Training LF GP on {len(X_lf4)} points ...")
    lf_gp = GaussianProcessRegressor(
        kernel=_lf_kernel(), n_restarts_optimizer=3, normalize_y=True
    )
    lf_gp.fit(sc3.transform(X_lf4[:, _STATE]), y_lf)

    rho       = _estimate_rho(lf_gp, sc3, hf_obs, y_hf)
    residuals = y_hf - rho * lf_gp.predict(sc3.transform(hf_obs[:, _STATE]))

    print(f"Training MFGP residual GP on {n_obs} HF points ...")
    res_gp = GaussianProcessRegressor(
        kernel=_rbf_kernel(4), n_restarts_optimizer=5, normalize_y=True
    )
    res_gp.fit(sc4.transform(hf_obs[:, _FULL]), residuals)

    mu_mf, std_mf = _predict_mfgp(best_lf, lf_gp, res_gp, sc3, sc4, rho)
    rul_mf        = _rul(cycles, mu_mf, hf_obs[-1, 0])

    # --- Model 2: HF-state GP (early-life state features only, no LF prior) ---
    print(f"Training HF-state GP on {n_obs} HF points ...")
    hf_state_gp = GaussianProcessRegressor(
        kernel=_rbf_kernel(4), n_restarts_optimizer=5, normalize_y=True
    )
    hf_state_gp.fit(sc4.transform(hf_obs[:, _FULL]), y_hf)

    mu_hf, std_hf = _predict_hf_state(best_lf, hf_state_gp, sc4)
    rul_hf        = _rul(cycles, mu_hf, hf_obs[-1, 0])

    # --- Model 3: Q-only GP (cycle number → Q, no physics features) ---
    print(f"Training Q-only GP on {n_obs} HF points ...")
    qonly_gp = GaussianProcessRegressor(
        kernel=_rbf_kernel(1), n_restarts_optimizer=5, normalize_y=True
    )
    qonly_gp.fit(sc1.transform(hf_obs[:, 0:1]), y_hf)

    mu_q, std_q = _predict_q_only(cycles, qonly_gp, sc1)
    rul_q       = _rul(cycles, mu_q, hf_obs[-1, 0])

    print(f"\n--- RUL comparison (observed up to cycle {int(hf_obs[-1, 0])}) ---")
    _print_rul("MFGP",          rul_mf, true_eol_cycle)
    _print_rul("HF-state GP",   rul_hf, true_eol_cycle)
    _print_rul("Q-only GP",     rul_q,  true_eol_cycle)
    print(f"  {'True EOL':<22} cycle {true_eol_cycle}")

    predictions = [
        (mu_mf, std_mf, "MFGP",        "tab:red",    rul_mf),
        (mu_hf, std_hf, "HF-state GP", "tab:green",  rul_hf),
        (mu_q,  std_q,  "Q-only GP",   "tab:orange", rul_q),
    ]
    _plot(lf_trajs, hf_obs, hf_full, cycles, predictions, n_obs)


if __name__ == "__main__":
    main()
