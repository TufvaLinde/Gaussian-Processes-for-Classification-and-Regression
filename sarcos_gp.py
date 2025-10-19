
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import mean_squared_error
from time import time

import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "figure.figsize": (5, 4),
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "grid.color": "0.9",
    "grid.linewidth": 0.4,
})

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------
train_data = loadmat("sarcos_inv.mat")
test_data  = loadmat("sarcos_inv_test.mat")

X_train = train_data["sarcos_inv"][:, :21]
y_train = train_data["sarcos_inv"][:, 21]
X_test  = test_data["sarcos_inv_test"][:, :21]
y_test  = test_data["sarcos_inv_test"][:, 21]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ------------------------------------------------------------
# 2. Subsample for computational feasibility
# ------------------------------------------------------------
rng = np.random.RandomState(0)  # fixed seed for reproducibility
n_train = 2000
subset = rng.choice(len(X_train), n_train, replace=False)
X_sub, y_sub = X_train[subset], y_train[subset]

# ------------------------------------------------------------
# 3. Define kernel and GP model
# ------------------------------------------------------------
kernel = (1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e4))
          + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e2)))
gp = GaussianProcessRegressor(kernel=kernel,
                              n_restarts_optimizer=5,
                              normalize_y=True,
                              random_state=0)

# ------------------------------------------------------------
# 4. Fit model and extract optimized hyperparameters
# ------------------------------------------------------------
t0 = time()
gp.fit(X_sub, y_sub)
elapsed = time() - t0

prod = gp.kernel_.k1
const = prod.k1
rbf   = prod.k2
white = gp.kernel_.k2

sigma_f2 = float(const.constant_value)
ell = float(rbf.length_scale)
sigma_n2 = float(white.noise_level)

# ------------------------------------------------------------
# 5. Evaluate performance
# ------------------------------------------------------------
y_pred, y_std = gp.predict(X_test, return_std=True)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
lml = float(gp.log_marginal_likelihood_value_)

print(f"\nOptimized kernel:\n{gp.kernel_}")
print(f"Training time: {elapsed:.1f}s")
print(f"σ_f² = {sigma_f2:.4f}  (σ_f = {sigma_f2**0.5:.4f})")
print(f"ℓ = {ell:.4f}  σ_n² = {sigma_n2:.6f}")
print(f"Test RMSE = {rmse:.3f}")
print(f"Log marginal likelihood = {lml:.2f}")

# ------------------------------------------------------------
# 6. Save results for reproducibility
# ------------------------------------------------------------
os.makedirs("assets", exist_ok=True)
results = {
    "seed": 0,
    "n_train": n_train,
    "sigma_f2": sigma_f2,
    "sigma_f": sigma_f2**0.5,
    "ell": ell,
    "sigma_n2": sigma_n2,
    "rmse": rmse,
    "log_marginal_likelihood": lml,
    "training_time_s": elapsed
}
with open("assets/sarcos_gp_results.json", "w") as f:
    json.dump(results, f, indent=2)

# ------------------------------------------------------------
# 7. Predicted vs. true plot
# ------------------------------------------------------------
plt.figure(figsize=(5, 5))
plt.scatter(y_test, y_pred, s=8, color="black", alpha=0.5)
lims = [y_test.min(), y_test.max()]
plt.plot(lims, lims, "k--", lw=1)
plt.xlabel("True torque")
plt.ylabel("Predicted torque")
plt.title("SARCOS GP Regression (test set)")
plt.tight_layout()
plt.savefig("assets/sarcos_gp_results.pdf", bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# 8. 1D slice visualization
# ------------------------------------------------------------
feature_idx = 0
X_mean = np.mean(X_sub, axis=0)
x_grid = np.linspace(np.min(X_train[:, feature_idx]),
                     np.max(X_train[:, feature_idx]), 200)
X_grid = np.tile(X_mean, (200, 1))
X_grid[:, feature_idx] = x_grid

y_pred_line, y_std_line = gp.predict(X_grid, return_std=True)

plt.figure()
plt.plot(x_grid, y_pred_line, color="black", lw=1.5, label="Posterior mean")
plt.fill_between(x_grid, y_pred_line - 2*y_std_line,
                 y_pred_line + 2*y_std_line,
                 color="gray", alpha=0.25, label="95% CI")
plt.scatter(X_sub[:, feature_idx], y_sub, s=5,
            color="black", alpha=0.3, label="Train samples")
plt.xlabel("Joint position 0")
plt.ylabel("Torque (target)")
plt.title("Gaussian Process regression on SARCOS (1D slice)")
plt.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig("assets/sarcos_gp_slice.pdf", bbox_inches="tight")
plt.show()