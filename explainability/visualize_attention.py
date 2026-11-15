
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt

from models.transformer import ECGTransformer


# Configuration
SAMPLE_INDEX = 0
LEAD_INDEX = 1  # Lead II
SAMPLE_RATE = 100

Path("results").mkdir(exist_ok=True)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# Load test data
data = np.load("data/processed/test.npz")
X = data["X"]
y = data["y"]

ecg = torch.tensor(
    X[SAMPLE_INDEX:SAMPLE_INDEX + 1],
    dtype=torch.float32
).to(device)

true_label = int(y[SAMPLE_INDEX])


# Load trained model
model = ECGTransformer().to(device)

state = torch.load(
    "models/ssl_finetuned.pth",
    map_location=device
)

model.load_state_dict(state)
model.eval()


# Get prediction and attention weights
with torch.no_grad():
    logits, attentions = model(ecg)
    probabilities = torch.softmax(logits, dim=1)
    prediction = int(torch.argmax(probabilities, dim=1).item())
    confidence = float(probabilities[0, prediction].item())


# Attention rollout
num_patches = attentions[0].shape[-1]

rollout = torch.eye(
    num_patches,
    device=device
).unsqueeze(0)

for attention in attentions:
    # Average attention across heads
    attention = attention.mean(dim=1)

    # Add residual connections
    identity = torch.eye(
        num_patches,
        device=device
    ).unsqueeze(0)

    attention = attention + identity

    # Normalize rows
    attention = attention / attention.sum(
        dim=-1,
        keepdim=True
    )

    rollout = torch.bmm(attention, rollout)

# Average incoming attention across query positions
importance = rollout.mean(dim=1).squeeze(0)

importance = importance.cpu().numpy()

# Normalize importance to [0, 1]
importance = (
    importance - importance.min()
) / (
    importance.max() - importance.min() + 1e-8
)


# Prepare waveform
signal = X[SAMPLE_INDEX, LEAD_INDEX]
time = np.arange(len(signal)) / SAMPLE_RATE

patch_size = len(signal) // num_patches
patch_times = np.arange(num_patches) * patch_size / SAMPLE_RATE


# Plot waveform and attention
fig, ax = plt.subplots(figsize=(15, 5))

for i, score in enumerate(importance):
    start = patch_times[i]
    end = start + patch_size / SAMPLE_RATE

    ax.axvspan(
        start,
        end,
        color="red",
        alpha=float(0.05 + 0.35 * score)
    )

ax.plot(time, signal, linewidth=0.8, color="black")

label_names = {0: "Normal Sinus Rhythm", 1: "Atrial Fibrillation"}

ax.set_title(
    f"ECG Attention Visualization | "
    f"True: {label_names[true_label]} | "
    f"Predicted: {label_names[prediction]} "
    f"({confidence:.1%})"
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Normalized amplitude")
ax.grid(alpha=0.2)

plt.tight_layout()

output_path = "results/attention_sample.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("\nTrue label:", label_names[true_label])
print("Predicted label:", label_names[prediction])
print(f"Prediction confidence: {confidence:.2%}")
print("Attention visualization saved:", output_path)

plt.show()
