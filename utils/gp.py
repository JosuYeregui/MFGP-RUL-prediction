import warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel as C, Matern, WhiteKernel, DotProduct)
from sklearn.preprocessing import StandardScaler
#import GPy

warnings.filterwarnings("ignore")


def metrics(y_true, mean, std):
    """(RMSE, mean 95% interval width, 95% coverage)."""
    rmse = float(np.sqrt(np.mean((y_true - mean) ** 2)))
    width = float(np.mean(2 * 1.96 * std))
    cover = float(np.mean(np.abs(y_true - mean) <= 1.96 * std))
    return rmse, width, cover


def fit_single(x, y):
    xs = StandardScaler().fit(x.reshape(-1, 1))
    kernel = (C(1.0, (1e-3, 1e3)) * Matern(1.0, (1e-2, 1e2), nu=2.5)
              + WhiteKernel(1.0, (1e-4, 1e2)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True,
                                  n_restarts_optimizer=8, random_state=0)
    gp.fit(xs.transform(x.reshape(-1, 1)), y)
    return gp, xs


def predict_single(model, x):
    gp, xs = model
    m, s = gp.predict(xs.transform(x.reshape(-1, 1)), return_std=True)
    return m, s

def fit_map(X, y):
    X = np.asarray(X, float).reshape(len(np.atleast_1d(y)), -1)
    xs = StandardScaler().fit(X)
    kernel = (C(1.0, (1e-3, 1e3)) * Matern(1.0, (1e-2, 1e2), nu=2.5)
              + WhiteKernel(1.0, (5e-2, 1e2)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True,
                                  n_restarts_optimizer=8, random_state=0)
    gp.fit(xs.transform(X), y)
    return gp, xs


def predict_map(model, X):
    gp, xs = model
    X = np.asarray(X, float)
    X = X.reshape(X.shape[0], -1)
    m, s = gp.predict(xs.transform(X), return_std=True)
    return m, s


# Coregionalized GP I asked Claude to do. This lead to nothing but looks nice
# --------------------------------------------------------------------------
# coregionalized GP:  cycles -> [channels] jointly
#   coupled=True  -> ICM with rank-1 cross-output coupling
#   coupled=False -> same model, coupling fixed off (independent per channel)
# --------------------------------------------------------------------------
# def fit_coreg(x, Y, coupled=True,
#               max_train=None, lengthscale_prior=None, fix_base_variance=False):
#     """x: (n,) cycles.  Y: (n, D) channel values in CHANNELS order.
#
#     Optional (all default to the plain-ICM behaviour, so leaving them off
#     reproduces the original fit exactly):
#       max_train         : if set and n > max_train, evenly subsample the
#                           training points (a dense grid over-samples a smooth
#                           GP and blows up the cubic cost; ~40 is plenty).
#       lengthscale_prior : (E, V) -> Gamma prior with that mean/variance on the
#                           shared base lengthscale. Stops the fit collapsing to a
#                           tiny lengthscale that interpolates high-frequency
#                           reconstruction wiggle. Encodes "slowly-varying"; it is
#                           a smoothness choice, not tuned to the validation score.
#       fix_base_variance : fix base-kernel variance to 1 so the coregionalization
#                           B carries the per-output scale (avoids their tug-of-war).
#     """
#     np.random.seed(0)
#     x = np.asarray(x, float); Y = np.asarray(Y, float)
#
#     if max_train is not None and len(x) > max_train:
#         order = np.argsort(x)
#         sel = np.unique(order[np.linspace(0, len(x) - 1, max_train).round().astype(int)])
#         x, Y = x[sel], Y[sel]
#
#     D = Y.shape[1]
#     xm, xsd = x.mean(), x.std()
#     ym, ysd = Y.mean(0), Y.std(0)
#     Xs = ((x - xm) / xsd).reshape(-1, 1)
#     Ys = [((Y[:, d] - ym[d]) / ysd[d]).reshape(-1, 1) for d in range(D)]
#
#     K = GPy.util.multioutput.ICM(1, D, GPy.kern.Matern52(1), W_rank=1)
#     if fix_base_variance:
#         K.Mat52.variance.fix(1.0)
#     if lengthscale_prior is not None:
#         K.Mat52.lengthscale.set_prior(GPy.priors.Gamma.from_EV(*lengthscale_prior))
#     if not coupled:
#         K.B.W[:] = 0.0
#         K.B.W.fix()
#
#     m = GPy.models.GPCoregionalizedRegression([Xs] * D, Ys, kernel=K)
#     m.optimize_restarts(4, max_iters=1000, verbose=False, robust=True)
#     return {"m": m, "xm": xm, "xsd": xsd, "ym": ym, "ysd": ysd}


# def predict_coreg(fit, d, x):
#     """Predict channel index d at cycles x. Returns (mean, std) in raw units."""
#     Xs = ((x - fit["xm"]) / fit["xsd"]).reshape(-1, 1)
#     idx = np.full((len(Xs), 1), d)
#     mn, vr = fit["m"].predict(np.hstack([Xs, idx]),
#                               Y_metadata={"output_index": idx.astype(int)})
#     mean = mn[:, 0] * fit["ysd"][d] + fit["ym"][d]
#     std = np.sqrt(np.clip(vr[:, 0], 0, None)) * fit["ysd"][d]
#     return mean, std