
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from models.transformer import ECGTransformer


# Device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# Load test data
data = np.load("data/processed/test.npz")
X = torch.tensor(data["X"], dtype=torch.float32).to(device)
y = data["y"]

# Load fine-tuned model
model = ECGTransformer().to(device)
model.load_state_dict(
    torch.load("models/ssl_finetuned.pth", map_location=device)
)
model.eval()

# Predict all test recordings
with torch.no_grad():
    logits, _ = model(X)
    probabilities = torch.softmax(logits, dim=1)
    predictions = torch.argmax(probabilities, dim=1).cpu().numpy()
    confidence = probabilities.max(dim=1).values.cpu().numpy()

names = {
    0: "Normal",
    1: "AF"
}

correct_normal = []
correct_af = []
wrong_normal = []
wrong_af = []

for i in range(len(y)):
    actual = int(y[i])
    predicted = int(predictions[i])

    if actual == 0 and predicted == 0:
        correct_normal.append(i)
    elif actual == 1 and predicted == 1:
        correct_af.append(i)
    elif actual == 0 and predicted == 1:
        wrong_normal.append(i)
    else:
        wrong_af.append(i)

print("\nTEST SET PREDICTION SUMMARY")
print("=" * 45)

print("Correct Normal:", len(correct_normal))
print("Correct AF:", len(correct_af))
print("Normal predicted as AF:", len(wrong_normal))
print("AF predicted as Normal:", len(wrong_af))

print("\nEXAMPLE RECORDINGS")
print("=" * 45)

groups = [
    ("Correct Normal", correct_normal),
    ("Correct AF", correct_af),
    ("Wrong Normal -> AF", wrong_normal),
    ("Wrong AF -> Normal", wrong_af)
]

for group_name, indices in groups:
    print(f"\n{group_name}:")

    for i in indices[:5]:
        print(
            f"Index: {i:3d} | "
            f"Actual: {names[int(y[i])]:6s} | "
            f"Predicted: {names[int(predictions[i])]:6s} | "
            f"Confidence: {confidence[i]:.2%}"
        )
