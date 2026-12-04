import numpy as np

N_SIMULATIONS = 100
N_CYCLES = 1000


def generate_lf_data(n_simulations=N_SIMULATIONS, n_cycles=N_CYCLES, seed=42):
    rng = np.random.default_rng(seed)

    a_n     = rng.uniform(0.02, 0.08, n_simulations)
    a_p     = rng.uniform(0.02, 0.08, n_simulations)
    a_l     = rng.uniform(0.04, 0.16, n_simulations)
    alpha_n = rng.uniform(0.5,  1.5,  n_simulations)
    alpha_p = rng.uniform(0.5,  1.5,  n_simulations)
    alpha_l = rng.uniform(0.4,  1.2,  n_simulations)

    t      = np.arange(n_cycles, dtype=float)
    t_norm = t / n_cycles

    trajs = []
    for i in range(n_simulations):
        lam_n = a_n[i] * t_norm ** alpha_n[i]
        lam_p = a_p[i] * t_norm ** alpha_p[i]
        lli   = a_l[i] * t_norm ** alpha_l[i]
        Q     = np.clip(1.0 - lam_n - lam_p - lli, 0.0, 1.0)
        trajs.append(np.column_stack([t, lam_n, lam_p, lli, Q]))

    return trajs
