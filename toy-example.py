import numpy as np, matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel
from sklearn.metrics import mean_squared_error

# data
rng = np.random.RandomState(0)
X = np.linspace(0, 10, 15).reshape(-1, 1)
y = np.sin(X).ravel() + rng.normal(0, 0.2, X.shape[0])
X_pred = np.linspace(0, 10, 400).reshape(-1, 1)
y_true = np.sin(X_pred).ravel()

kernels = {
    "RBF": 1.0*RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
    "Matern32": 1.0*Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1),
    "RQ": 1.0*RationalQuadratic(length_scale=1.0, alpha=1.0) + WhiteKernel(noise_level=0.1),
}

rows = []
for name, k in kernels.items():
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=5, random_state=0)
    gp.fit(X, y)
    y_mean, y_std = gp.predict(X_pred, return_std=True)
    rmse = np.sqrt(mean_squared_error(y_true, y_mean))
    lml  = gp.log_marginal_likelihood_value_
    rows.append((name, rmse, lml, str(gp.kernel_)))

    plt.figure(figsize=(4.2,3.0))
    plt.scatter(X, y, s=20, c="k", label="Train")
    plt.plot(X_pred, y_true, "--", c="0.5", lw=1, label="True")
    plt.plot(X_pred, y_mean, c="k", lw=1.3, label="Posterior mean")
    plt.fill_between(X_pred.ravel(), y_mean-2*y_std, y_mean+2*y_std, color="0.7", alpha=0.3, label="95% CI")
    plt.xlabel("$x$"); plt.ylabel("$y$")
    plt.title(f"Toy GP ({name})")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"assets/toy_gp_{name}.pdf", bbox_inches="tight")
    plt.close()

print("{:<9} {:>8} {:>12}".format("Kernel","RMSE","LogML"))
for r in rows:
    print("{:<9} {:>8.3f} {:>12.2f}".format(r[0], r[1], r[2]))