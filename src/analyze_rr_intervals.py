
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pathlib import Path

SAMPLE_RATE = 100
Path("results").mkdir(exist_ok=True)

data = np.load("data/processed/train.npz")
X, y = data["X"], data["y"]

results = {0: [], 1: []}

for signal, label in zip(X, y):

    # Use Lead II
    ecg = signal[1]

    # Detect R-peaks in both polarities
    positive, p = find_peaks(
        ecg, distance=30, prominence=0.8
    )
    negative, n = find_peaks(
        -ecg, distance=30, prominence=0.8
    )

    peaks = positive if p["prominences"].sum() >= n["prominences"].sum() else negative

    if len(peaks) < 3:
        continue

    rr = np.diff(peaks) / SAMPLE_RATE

    # Remove implausible intervals for this exploratory analysis
    rr = rr[(rr >= 0.3) & (rr <= 2.0)]

    if len(rr) < 2:
        continue

    mean_rr = np.mean(rr)
    sdnn = np.std(rr, ddof=1)

    results[int(label)].append((mean_rr, sdnn))


# Print statistics
for label, name in [(0, "Normal"), (1, "AF")]:
    values = np.array(results[label])

    print(f"\n{name}")
    print("Usable recordings:", len(values))
    if len(values):
        print(f"Mean RR: {values[:, 0].mean():.3f} seconds")
        print(f"Mean SDNN: {values[:, 1].mean():.3f} seconds")


# Plot distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for label, name in [(0, "Normal"), (1, "AF")]:
    values = np.array(results[label])
    if len(values):
        axes[0].hist(
            values[:, 0],
            bins=25,
            alpha=0.5,
            label=name
        )
        axes[1].hist(
            values[:, 1],
            bins=25,
            alpha=0.5,
            label=name
        )

axes[0].set_title("Mean RR Interval")
axes[0].set_xlabel("Seconds")
axes[0].set_ylabel("Recordings")
axes[0].legend()

axes[1].set_title("SDNN (RR Variability)")
axes[1].set_xlabel("Seconds")
axes[1].set_ylabel("Recordings")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/rr_interval_analysis.png", dpi=300)
print("\nSaved results/rr_interval_analysis.png")

plt.show()
