# -*- coding: utf-8 -*-
import numpy as np
from scipy.linalg import solve_triangular, cho_solve, cholesky
import matplotlib.pyplot as plt
import time

class GaussianProcessRegressor:
    def __init__(self, length_scale=1.0, signal_variance=1.0, noise_variance=1e-6):

        self.length_scale = length_scale
        self.signal_variance = signal_variance
        self.noise_variance = noise_variance
        self.X_train = None
        self.y_train = None
        self.L = None # Cholesky decomposition of the kernel matrix
        self.alpha = None # Precomputed for mean prediction

    def _kernel(self, X1, X2):

        sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
        return self.signal_variance * np.exp(-0.5 / self.length_scale**2 * sqdist) * np.exp(-2 * np.sin(np.pi * sqdist)**2/ self.length_scale**2)

    def fit(self, X, y):

        self.X_train = X
        self.y_train = y

        K = self._kernel(self.X_train, self.X_train)
        K_noisy = K + self.noise_variance * np.eye(len(self.X_train))
        self.L = cholesky(K_noisy, check_finite=False)
        
        self.alpha = cho_solve((self.L, True), y) # L is the lower triangle matrix


    def predict(self, X_s):
        if self.L is None:
            raise RuntimeError("The model must be fitted before making predictions.")

        K_s = self._kernel(self.X_train, X_s)
        K_ss = self._kernel(X_s, X_s)

        mu_s = K_s.T @ self.alpha
        
        v = solve_triangular(self.L, K_s, lower=True)
        cov_s = K_ss - v.T @ v

        return mu_s, cov_s
    
import numpy as np
import matplotlib.pyplot as plt

class IterativeGaussianProcessRegressor:
    def __init__(self, length_scale=1.0, signal_variance=1.0, noise_variance=1e-6):

        self.length_scale = length_scale
        self.signal_variance = signal_variance
        self.noise_variance = noise_variance
        self.X_train = None
        self.y_train = None
        self.alpha = None # Solved for iteratively

    def _kernel(self, X1, X2):

        sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
        return self.signal_variance * np.exp(-0.5 / self.length_scale**2 * sqdist)

    def _conjugate_gradient(self, A, b, max_iter=100, tol=1e-6):

        x = np.zeros_like(b)
        r = b - A @ x
        p = r.copy()
        rs_old = r.T @ r

        for i in range(max_iter):
            Ap = A @ p
            alpha = rs_old / (p.T @ Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = r.T @ r
            if np.sqrt(rs_new) < tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x

    def fit(self, X, y, max_iter=1000):

        self.X_train = X
        self.y_train = y

        K_noisy = self._kernel(self.X_train, self.X_train) + \
                  self.noise_variance * np.eye(len(self.X_train))
        
        self.alpha = self._conjugate_gradient(K_noisy, self.y_train, max_iter=max_iter)


    def predict(self, X_s, max_iter=1000):

        if self.alpha is None:
            raise RuntimeError("The model must be fitted before making predictions.")

        K_s = self._kernel(self.X_train, X_s)
        K_ss = self._kernel(X_s, X_s)
        mu_s = K_s.T @ self.alpha
        
        K_noisy = self._kernel(self.X_train, self.X_train) + \
                  self.noise_variance * np.eye(len(self.X_train))
        
        V = np.array([self._conjugate_gradient(K_noisy, K_s[:,i], max_iter=max_iter) for i in range(K_s.shape[1])]).T
        
        cov_s = K_ss - K_s.T @ V

        return mu_s, cov_s
    
# 1. Generate some synthetic data
def true_function(X):
    return np.sin(X * 2 * np.pi).ravel()

# Training data
# X_train = np.array([-1.5, -1, -0.75, -0.4, -0.25, 0, 0.25, 0.5, 0.75, 1.25, 1.6]).reshape(-1, 1)
X_train = np.linspace(-2, 0, 20).reshape(-1, 1)
y_train = true_function(X_train) + 0.1 * np.random.randn(len(X_train))

# Test data for prediction
X_test = np.linspace(-2, 2, 2000).reshape(-1, 1)

# 2. Initialize and fit the model
# These hyperparameters could be optimized, e.g., using maximum likelihood estimation
gp = GaussianProcessRegressor(length_scale=0.3, signal_variance=1.0, noise_variance=0.1**2)
# gp = IterativeGaussianProcessRegressor(length_scale=0.3, signal_variance=1.0, noise_variance=0.1**2)
start = time.time()
gp.fit(X_train, y_train)
end = time.time()
print("Elapsed train: ", (end - start)*1000, " ms")

# 3. Make predictions
start = time.time()
mu_s, cov_s = gp.predict(X_test)
std_s = np.sqrt(np.diag(cov_s)) # Get the standard deviation from the covariance diagonal
end = time.time()
print("Elapsed test: ", (end - start)*1000, " ms")

# 4. Plot the results
plt.figure(figsize=(10, 6))
# Plot the true function
plt.plot(X_test, true_function(X_test), 'b--', label='True Function')
# Plot the training data
plt.plot(X_train, y_train, 'ro', label='Training Data')
# Plot the GPR mean prediction
plt.plot(X_test, mu_s, 'k-', label='GPR Mean')
# Plot the confidence interval (e.g., 95%)
plt.fill_between(X_test.ravel(),
                 mu_s - 1.96 * std_s,
                 mu_s + 1.96 * std_s,
                 alpha=0.2, color='gray', label='95% Confidence Interval')
plt.title('Gaussian Process Regression')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()