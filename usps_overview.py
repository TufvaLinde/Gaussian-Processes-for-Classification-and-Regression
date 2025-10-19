
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.figsize": (6, 2),
})

data = loadmat("usps_resampled.mat")
X_train = data["train_patterns"].T 
Y_train = data["train_labels"].T 

idx = np.random.choice(len(X_train), 10, replace=False)
samples = X_train[idx]
labels = np.argmax(Y_train[idx], axis=1)

fig, axes = plt.subplots(1, 10, figsize=(10, 1.5))
for ax, img, label in zip(axes, samples, labels):
    ax.imshow(img.reshape(16, 16), cmap="gray_r", interpolation="nearest")
    ax.set_title(str(label), fontsize=9, pad=2)
    ax.axis("off")

plt.tight_layout()
os.makedirs("assets", exist_ok=True)
plt.savefig("assets/usps_overview.pdf", bbox_inches="tight")
plt.close()
print("Saved → assets/usps_overview.pdf")


import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

paths = [
    "assets/usps_overview1.pdf",
    "assets/usps_overview2.pdf",
    "assets/usps_overview3.pdf",
]
imgs = [mpimg.imread(p) for p in paths]

fig, axes = plt.subplots(len(imgs), 1, figsize=(10, 4.5))
for ax, img in zip(axes, imgs):
    ax.imshow(img)
    ax.axis("off")

plt.tight_layout()
os.makedirs("assets", exist_ok=True)
plt.savefig("assets/usps_overview_combined.pdf", bbox_inches="tight")
plt.close()
print("Saved combined dataset figure → assets/usps_overview_combined.pdf")