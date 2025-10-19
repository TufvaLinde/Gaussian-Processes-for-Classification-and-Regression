
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.io import loadmat
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------------------------------------------------------
# aesthetics :D
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "figure.figsize": (5, 4),
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.color": "black",
    "ytick.color": "black",
    "grid.color": "0.9",
    "grid.linewidth": 0.4,
})
os.makedirs("assets", exist_ok=True)

# ---------------------------------------------------------------------
def load_binary_usps(d1=3, d2=8, path="usps_resampled.mat"):
    data = loadmat(path)
    train_p, train_l = data["train_patterns"], data["train_labels"]
    test_p, test_l = data["test_patterns"], data["test_labels"]

    ind1 = train_l[d1, :] == 1
    ind2 = train_l[d2, :] == 1
    x = np.hstack((train_p[:, ind1], train_p[:, ind2])).T
    y = np.hstack((np.ones(np.sum(ind1)), -np.ones(np.sum(ind2))))

    t1 = test_l[d1, :] == 1
    t2 = test_l[d2, :] == 1
    xx = np.hstack((test_p[:, t1], test_p[:, t2])).T
    yy = np.hstack((np.ones(np.sum(t1)), -np.ones(np.sum(t2))))
    return x, y, xx, yy

# ------------------------------------------------
def save_confusion(cm, acc, title, path):
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Greys", interpolation="none")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["3", "8"])
    ax.set_yticklabels(["3", "8"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\nAccuracy = {acc*100:.1f}%")
    norm = cm / (cm.max() if cm.max() > 0 else 1)
    for i in range(2):
        for j in range(2):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()

# ---------------------------------------------------------------------
def stack_confusions(paths, out_path):
    """Combine multiple confusion matrices side by side for visual comparison."""
    imgs = [plt.imread(p) for p in paths]
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    if n == 1:
        axes = [axes]
    for ax, img in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()

# ---------------------------------------------------------------------
def save_example_grid(X, y_true, y_pred, d1=3, d2=8, n_each=10, path="assets/usps_pred_examples.png"):
    import matplotlib.patheffects as pe

    idx_c1 = np.where((y_true == 1) & (y_pred == 1))[0]
    idx_c2 = np.where((y_true == -1) & (y_pred == -1))[0]
    idx_m1 = np.where((y_true == 1) & (y_pred == -1))[0]
    idx_m2 = np.where((y_true == -1) & (y_pred == 1))[0]

    def pick(idx, k):
        if len(idx) == 0:
            return np.array([], dtype=int)
        return np.random.choice(idx, min(k, len(idx)), replace=False)

    rows = [pick(idx_c1, n_each), pick(idx_c2, n_each),
            pick(idx_m1, n_each), pick(idx_m2, n_each)]
    labels = [f"Correct {d1}", f"Correct {d2}", f"{d1}→{d2}", f"{d2}→{d1}"]
    ncols = max(len(r) for r in rows)

    fig, axes = plt.subplots(4, ncols, figsize=(ncols*0.9, 4.5))
    axes = np.atleast_2d(axes)

    for i, row in enumerate(rows):
        for j in range(ncols):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(row):
                img = X[row[j]].reshape(16, 16)
                ax.imshow(img, cmap="gray_r", interpolation="nearest")
    
        ax0 = axes[i, 0]
        ax0.text(-2.5, 8, labels[i],
                 va="center", ha="right", fontsize=10, weight="bold",
                 path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    plt.subplots_adjust(left=0.08, right=0.98, hspace=0.4, wspace=0.2)
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()

# -------------------------------------------------------------------------------------------------
X_train, y_train, X_test, y_test = load_binary_usps(3, 8)
n_train = min(1000, len(X_train))
n_test = min(500, len(X_test))
idx_tr = np.random.choice(len(X_train), n_train, replace=False)
idx_te = np.random.choice(len(X_test), n_test, replace=False)
X_tr, y_tr = X_train[idx_tr], y_train[idx_tr]
X_te, y_te = X_test[idx_te], y_test[idx_te]

kernels = {
    "RBF": 1.0 * RBF(length_scale=5.0),
    "Matern32": 1.0 * Matern(length_scale=5.0, nu=1.5),
    "RQ": 1.0 * RationalQuadratic(length_scale=5.0, alpha=1.0),
}

results = []
conf_paths = []

for name, kernel in kernels.items():
    print(f"\n=== Kernel: {name} ===")
    gpc = GaussianProcessClassifier(kernel=kernel, max_iter_predict=100)
    gpc.fit(X_tr, y_tr)
    print("Optimized kernel:", gpc.kernel_)
    y_pred = gpc.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    try:
        lml = gpc.log_marginal_likelihood()
    except Exception:
        lml = np.nan
    print(f"Test accuracy: {acc:.3f} | Log marginal likelihood: {lml:.2f}")
    cm = confusion_matrix(y_te, y_pred, labels=[1, -1])
    path = f"assets/usps_confusion_{name}.png"
    save_confusion(cm, acc, f"GP ({name})", path)
    conf_paths.append(path)
    results.append((name, acc, lml, str(gpc.kernel_)))

stack_confusions(conf_paths, "assets/usps_confusion_compare.png")
save_example_grid(X_te, y_te, y_pred, path="assets/usps_pred_examples.png")



print("\nKernel comparison:")
print("{:<10} {:>8} {:>12}  {}".format("Kernel", "Acc", "LML", "Optimized kernel"))
for name, acc, lml, kern in results:
    print(f"{name:<10} {acc:>8.3f} {lml:>12.2f}  {kern}")