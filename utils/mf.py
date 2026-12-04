import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import mc


def to_damage(ds, channels=("SOH", "LLI", "LAM_p", "LAM_n")):
    """A dataset from ``data.load()`` as (cycles, damage array (n, C))."""
    cols = [100.0 - ds["SOH"] if c == "SOH" else ds[c] for c in channels]
    return np.asarray(ds["cycles"], float), np.column_stack(cols)


def matern52(x1, x2, ell):
    dd = np.abs(np.asarray(x1, float)[:, None] - np.asarray(x2, float)[None, :]) / ell
    s = np.sqrt(5.0) * dd
    return (1.0 + s + s ** 2 / 3.0) * np.exp(-s)


def calibrate(x_hf, d_hf, ens, cutoff,
              warps=None,
              thin=4,
              disc_ell=200.0,
              disc_rel=0.12,
              disc_abs=0.5,
              noise=0.25,
              offset_sd=1.5,
              scale_sd=None,
              temper=1.0,
              channels=(0, 1, 2, 3)):
    """Weighted particle posterior over (ensemble member, warp)."""
    if warps is None:
        warps = np.linspace(0.15, 0.5, 20)
        #warps = [1.]
    x_hf = np.asarray(x_hf, float)
    d_hf = np.asarray(d_hf, float)
    tr = x_hf <= cutoff
    xt, yt = x_hf[tr][::thin], d_hf[tr][::thin]
    n, C = yt.shape
    if n < 8:
        raise ValueError("fewer than 8 high-fidelity points below the cutoff")

    sf = np.array([max(disc_abs, disc_rel * np.ptp(yt[:, c])) for c in range(C)])
    Mk = matern52(xt, xt, disc_ell)
    chol = [cho_factor(sf[c] ** 2 * Mk + noise ** 2 * np.eye(n), lower=True)
            for c in range(C)]

    fit_rho = scale_sd is not None
    p = 2 if fit_rho else 1                       # basis = [f, 1] or [1]
    m0 = np.array([1.0, 0.0])[:p] if fit_rho else np.zeros(1)
    S0i = np.diag(1.0 / (np.array([scale_sd, offset_sd])[:p] ** 2)) if fit_rho \
        else np.array([[1.0 / offset_sd ** 2]])
    logdetS0i = float(np.linalg.slogdet(S0i)[1])

    K = len(ens["dmg"])
    rk, rw, rll, rb = [], [], [], []
    for k in range(K):
        for w in warps:
            f, covers = mc.evaluate(ens, k, w, xt)
            if not covers:
                continue
            ll = 0.0
            beta = np.zeros((C, p))
            for c in channels:
                B = np.column_stack([f[c], np.ones(n)]) if fit_rho else np.ones((n, 1))
                r0 = yt[:, c] - (B @ m0 if fit_rho else f[c])
                G = np.column_stack([cho_solve(chol[c], B[:, j]) for j in range(p)])
                Mp = S0i + B.T @ G
                v = G.T @ r0
                Kir = cho_solve(chol[c], r0)
                quad = float(r0 @ Kir) - float(v @ np.linalg.solve(Mp, v))
                ll += -0.5 * quad - 0.5 * float(np.linalg.slogdet(Mp)[1]) \
                      + 0.5 * logdetS0i
                beta[c] = (m0 if fit_rho else 0.0) + np.linalg.solve(Mp, v)
            rk.append(k); rw.append(w); rll.append(ll); rb.append(beta.copy())

    ll = np.array(rll) * float(temper)
    wt = np.exp(ll - ll.max())
    wt /= wt.sum()
    return {"k": np.array(rk), "warp": np.array(rw), "beta": np.array(rb),
            "loglik": ll, "w": wt, "fit_rho": fit_rho,
            "xt": xt, "yt": yt, "chol": chol, "sf": sf, "ell": disc_ell,
            "ens": ens, "cutoff": float(cutoff),
            "ess": float(1.0 / np.sum(wt ** 2))}


def _curves(post, grid, top):
    idx = np.argsort(post["w"])[::-1][:top]
    w = post["w"][idx] / post["w"][idx].sum()
    xt, yt, ens = post["xt"], post["yt"], post["ens"]
    C = yt.shape[1]
    Kx = matern52(grid, xt, post["ell"])

    mus = np.empty((len(idx), C, len(grid)))
    sds = np.empty_like(mus)
    for j, i in enumerate(idx):
        k, wp = int(post["k"][i]), post["warp"][i]
        ftr, _ = mc.evaluate(ens, k, wp, xt)
        fte, _ = mc.evaluate(ens, k, wp, grid)
        b = post["beta"][i]
        for c in range(C):
            if post["fit_rho"]:
                ptr = b[c, 0] * ftr[c] + b[c, 1]
                pte = b[c, 0] * fte[c] + b[c, 1]
            else:
                ptr, pte = ftr[c] + b[c, 0], fte[c] + b[c, 0]
            kk = post["sf"][c] ** 2 * Kx
            mus[j, c] = pte + kk @ cho_solve(post["chol"][c], yt[:, c] - ptr)
            v = post["sf"][c] ** 2 - np.einsum(
                "ij,ij->i", kk, cho_solve(post["chol"][c], kk.T).T)
            sds[j, c] = np.sqrt(np.maximum(v, 0.0))
    return w, mus, sds


def predict(post, grid, top=400):
    grid = np.asarray(grid, float)
    w, mus, sds = _curves(post, grid, top)
    mean = np.einsum("j,jcg->cg", w, mus)
    second = np.einsum("j,jcg->cg", w, sds ** 2 + mus ** 2)
    return mean, np.sqrt(np.maximum(second - mean ** 2, 0.0))


# Claude used for post-processing
_Z = np.array([-1.6449, -0.6745, 0.0, 0.6745, 1.6449])
_ZW = np.array([0.10, 0.25, 0.30, 0.25, 0.10])

def eol_distribution(post, grid, level=20.0, top=400, channel=0):
    """Predictive distribution of the cycle at which `channel` reaches `level`.

    Mixes ensemble disagreement (which member / which warp) with discrepancy
    uncertainty (a correlated vertical shift, quadratured over five levels).
    Returns (cycles, weights); NaN entries = no crossing within `grid`.
    """
    grid = np.asarray(grid, float)
    w, mus, sds = _curves(post, grid, top)
    out, ww = [], []
    for j in range(len(w)):
        for z, zw in zip(_Z, _ZW):
            d = mus[j, channel] + z * sds[j, channel]
            i = np.flatnonzero(d >= level)
            out.append(grid[i[0]] if i.size else np.nan)
            ww.append(w[j] * zw)
    return np.array(out), np.array(ww)


def weighted_quantile(v, w, q):
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(np.shape(np.atleast_1d(q)), np.nan)
    v, w = v[ok], w[ok] / w[ok].sum()
    o = np.argsort(v)
    return np.interp(np.atleast_1d(q), np.cumsum(w[o]), v[o])


def crossing(grid, damage, level=20.0):
    """First cycle at which a damage curve reaches `level` (NaN if never)."""
    i = np.flatnonzero(np.asarray(damage) >= level)
    return float(np.asarray(grid)[i[0]]) if i.size else np.nan
