
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from models.transformer import ECGTransformer


import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--key", default="ssl_v3",
                    help="fine-tuned model key, e.g. ssl_v3, ts2vec, ssl_v2, supervised")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

CHECKPOINT = Path(f"models/finetuned/{args.key}_seed{args.seed}.pth")

LEAD_INDEX = 1
SAMPLE_RATE = 100

Path("results").mkdir(exist_ok=True)

# Select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# Load test dataset
data = np.load("data/processed/test.npz")
X = data["X"]
y = data["y"]

# Load the fine-tuned model
if not CHECKPOINT.exists():
    raise SystemExit(f"{CHECKPOINT} not found. Run src/finetune.py first.")

print("Model:", CHECKPOINT)

model = ECGTransformer().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

# Pick examples automatically: first correct Normal, first correct AF,
# first Normal misclassified as AF, first AF misclassified as Normal
with torch.no_grad():
    all_predictions = model(
        torch.tensor(X, dtype=torch.float32).to(device)
    )[0].argmax(dim=1).cpu().numpy()

SAMPLES = []
for true_label, predicted, description in [
    (0, 0, "Correct Normal"),
    (1, 1, "Correct AF"),
    (0, 1, "Normal misclassified as AF"),
    (1, 0, "AF misclassified as Normal"),
]:
    matches = np.where((y == true_label) & (all_predictions == predicted))[0]
    if len(matches):
        SAMPLES.append((int(matches[0]), description))

label_names = {
    0: "Normal",
    1: "Atrial Fibrillation"
}


def get_attention(signal):

    ecg = torch.tensor(
        signal[np.newaxis, :, :],
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        logits, attentions = model(ecg)

        probabilities = torch.softmax(logits, dim=1)
        prediction = int(logits.argmax(dim=1).item())

        confidence = float(
            probabilities[0, prediction].item()
        )

    # Attention rollout
    num_patches = attentions[0].shape[-1]

    rollout = torch.eye(
        num_patches,
        device=device
    ).unsqueeze(0)

    for attention in attentions:

        attention = attention.mean(dim=1)

        identity = torch.eye(
            num_patches,
            device=device
        ).unsqueeze(0)

        attention = attention + identity

        attention = attention / attention.sum(
            dim=-1,
            keepdim=True
        )

        rollout = torch.bmm(
            attention,
            rollout
        )

    importance = rollout.mean(
        dim=1
    ).squeeze(0)

    importance = importance.cpu().numpy()

    importance = (
        importance - importance.min()
    ) / (
        importance.max() - importance.min() + 1e-8
    )

    return prediction, confidence, importance


# Create comparison figure
fig, axes = plt.subplots(
    2,
    2,
    figsize=(17, 11),
    constrained_layout=True
)

axes = axes.flatten()

for ax, (index, description) in zip(axes, SAMPLES):

    signal = X[index, LEAD_INDEX]
    true_label = int(y[index])

    prediction, confidence, importance = get_attention(
        X[index]
    )

    time = np.arange(len(signal)) / SAMPLE_RATE

    num_patches = len(importance)
    patch_size = len(signal) // num_patches

    # Plot attention regions
    for patch_index, score in enumerate(importance):

        start = (
            patch_index * patch_size / SAMPLE_RATE
        )

        end = (
            (patch_index + 1) * patch_size / SAMPLE_RATE
        )

        ax.axvspan(
            start,
            end,
            color=plt.cm.Reds(score),
            alpha=0.35
        )

    # Plot ECG waveform
    ax.plot(
        time,
        signal,
        color="black",
        linewidth=0.8
    )

    correct = prediction == true_label
    status = "Correct" if correct else "Incorrect"

    ax.set_title(
        f"Index {index}: {description}\n"
        f"True: {label_names[true_label]} | "
        f"Predicted: {label_names[prediction]} "
        f"({confidence:.1%}) | {status}",
        fontsize=9,
        pad=10
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalized amplitude")
    ax.grid(alpha=0.2)


for ax in axes[len(SAMPLES):]:
    ax.axis("off")

# Shared color scale
scalar_map = ScalarMappable(
    norm=Normalize(vmin=0, vmax=1),
    cmap="Reds"
)

scalar_map.set_array([])

fig.colorbar(
    scalar_map,
    ax=axes.tolist(),
    label="Relative attention importance",
    shrink=0.85
)

fig.suptitle(
    f"ECG Transformer ({args.key}, seed {args.seed}): Attention Rollout (exploratory)",
    fontsize=16
)

# Save figure
output_path = f"results/attention_comparison_{args.key}.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nAttention comparison saved:", output_path)

# plt.show()  # uncomment to open a window locally
