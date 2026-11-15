
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FILES = {
    "Train": "data/processed/train.npz",
    "Validation": "data/processed/validation.npz",
    "Test": "data/processed/test.npz"
}

Path("results").mkdir(exist_ok=True)

datasets = {}

print("=" * 55)
print("ECG DATASET ANALYSIS")
print("=" * 55)

# Load and inspect datasets
for name, path in FILES.items():
    data = np.load(path)

    X = data["X"]
    y = data["y"]

    datasets[name] = (X, y)

    print(f"\n{name} dataset")
    print("-" * 40)
    print("Shape:", X.shape)
    print("Labels:", np.unique(y, return_counts=True))
    print("NaN values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())
    print("Mean:", X.mean())
    print("Standard deviation:", X.std())
    print("Minimum:", X.min())
    print("Maximum:", X.max())

    for label in np.unique(y):
        class_data = X[y == label]

        print(
            f"Class {label}: {len(class_data)} recordings | "
            f"Mean: {class_data.mean():.4f} | "
            f"Std: {class_data.std():.4f}"
        )


# Figure 1: Class distribution
fig1, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, (name, (X, y)) in zip(axes, datasets.items()):
    counts = [np.sum(y == 0), np.sum(y == 1)]

    ax.bar(["Normal", "AF"], counts)
    ax.set_title(f"{name} Class Distribution")
    ax.set_ylabel("Number of recordings")

fig1.tight_layout()
fig1.savefig("results/class_distribution.png", dpi=300)


# Figure 2: ECG waveforms and amplitude distributions
X_train, y_train = datasets["Train"]

fig2, axes = plt.subplots(2, 2, figsize=(14, 8))

for ax, (label, title) in zip(
    axes.flatten()[:2],
    [(0, "Normal ECG"), (1, "Atrial Fibrillation ECG")]
):
    indices = np.where(y_train == label)[0]
    sample = X_train[indices[0], 1]

    time = np.arange(len(sample)) / 100

    ax.plot(time, sample, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalized amplitude")
    ax.grid(alpha=0.2)

# Amplitude distributions
normal_values = X_train[y_train == 0, 1, :].flatten()
af_values = X_train[y_train == 1, 1, :].flatten()

axes[1, 0].hist(normal_values, bins=60)
axes[1, 0].set_title("Normal ECG Amplitude Distribution")
axes[1, 0].set_xlabel("Amplitude")

axes[1, 1].hist(af_values, bins=60)
axes[1, 1].set_title("AF ECG Amplitude Distribution")
axes[1, 1].set_xlabel("Amplitude")

fig2.tight_layout()
fig2.savefig("results/ecg_signal_analysis.png", dpi=300)

print("\nBoth figures saved successfully!")
print("- results/class_distribution.png")
print("- results/ecg_signal_analysis.png")

# Display both figures
plt.show()
