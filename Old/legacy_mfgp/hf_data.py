import numpy as np

N_CYCLES = 1000

_TRUE_PARAMS = dict(
    a_n=0.045, a_p=0.055, a_l=0.110,
    alpha_n=0.85, alpha_p=0.80, alpha_l=0.75,
)


def load_hf_data(n_observed=100, n_cycles=N_CYCLES, noise_std=0.005, seed=0):
    rng = np.random.default_rng(seed)
    p = _TRUE_PARAMS

    t      = np.arange(n_cycles, dtype=float)
    t_norm = t / n_cycles

    lam_n = p['a_n'] * t_norm ** p['alpha_n']
    lam_p = p['a_p'] * t_norm ** p['alpha_p']
    lli   = p['a_l'] * t_norm ** p['alpha_l']
    Q     = np.clip(1.0 - lam_n - lam_p - lli, 0.0, 1.0)

    full_traj = np.column_stack([t, lam_n, lam_p, lli, Q])

    obs = full_traj[:n_observed].copy()
    obs[:, 1:] += rng.normal(0.0, noise_std, (n_observed, 4))
    obs[:, 1:] = np.clip(obs[:, 1:], 0.0, None)

    return {'observed': obs, 'full': full_traj}
