import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb

from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from models.transformer import ECGTransformer


# Configuration
SEED = 42
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
TEMPERATURE = 0.2
SAMPLE_RATE = 100
MAX_SHIFT = 200          # samples (2 seconds)
LEAD_DROPOUT_PROB = 0.15

RAW_DIR = Path("data/raw/ecg_100hz")
POOL_CSV = Path("data/processed/ssl_pool.csv")
POOL_CACHE = Path("data/processed/ssl_pool.npy")
OUTPUT_PATH = "models/ssl_pretrained_v2.pth"

torch.manual_seed(SEED)
np.random.seed(SEED)

Path("models").mkdir(exist_ok=True)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


def load_pool():
    """Load the extra unlabeled recordings (folds 1-8 only), normalized
    per recording and lead (z-score)."""

    if POOL_CACHE.exists():
        print("Loading cached pool:", POOL_CACHE)
        return np.load(POOL_CACHE)

    pool = pd.read_csv(POOL_CSV)
    signals = []

    for path in tqdm(pool["filename_lr"], desc="Reading pool"):
        record = wfdb.rdrecord(str(RAW_DIR / path))
        ecg = np.nan_to_num(record.p_signal.T.astype(np.float32))

        assert ecg.shape == (12, 1000), f"Unexpected shape {ecg.shape} for {path}"

        mean = ecg.mean(axis=1, keepdims=True)
        std = ecg.std(axis=1, keepdims=True)
        signals.append((ecg - mean) / (std + 1e-8))

    signals = np.stack(signals).astype(np.float32)
    np.save(POOL_CACHE, signals)

    return signals


pool_X = load_pool()
train_X = np.load("data/processed/train.npz")["X"].astype(np.float32)

# Pretraining uses waveforms only; no diagnostic labels are loaded here.
X = torch.tensor(np.concatenate([pool_X, train_X], axis=0))

print("Extra unlabeled recordings:", len(pool_X))
print("Training-split recordings: ", len(train_X))
print("Total pretraining set:     ", tuple(X.shape))
print(f"Pool mean: {pool_X.mean():.4f}  std: {pool_X.std():.4f}")

loader = DataLoader(
    TensorDataset(X),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)


def augment_ecg(x):
    batch_size, channels, length = x.shape
    dev = x.device

    positions = torch.arange(length, device=dev).view(1, 1, length)

    # 1. Random circular time shift (keeps RR spacing except at the seam)
    shifts = torch.randint(
        -MAX_SHIFT, MAX_SHIFT + 1, (batch_size, 1, 1), device=dev
    )
    index = ((positions - shifts) % length).expand(batch_size, channels, length)
    x = torch.gather(x, 2, index)

    # 2. Amplitude scaling
    scale = torch.empty(batch_size, 1, 1, device=dev).uniform_(0.7, 1.3)
    x = x * scale

    # 3. Slow baseline wander (0.1-0.5 Hz sinusoid, shared across leads)
    time = positions.float() / SAMPLE_RATE
    freq = torch.empty(batch_size, 1, 1, device=dev).uniform_(0.1, 0.5)
    phase = torch.empty(batch_size, 1, 1, device=dev).uniform_(0, 2 * math.pi)
    amplitude = torch.empty(batch_size, 1, 1, device=dev).uniform_(0.0, 0.3)
    x = x + amplitude * torch.sin(2 * math.pi * freq * time + phase)

    # 4. Light Gaussian noise
    x = x + torch.randn_like(x) * 0.03

    # 5. Random lead dropout
    keep = (torch.rand(batch_size, channels, 1, device=dev) > LEAD_DROPOUT_PROB).float()
    x = x * keep

    return x


class ProjectionHead(nn.Module):
    def __init__(self, input_dim=64, projection_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, projection_dim)
        )

    def forward(self, x):
        return F.normalize(self.network(x), dim=1)


def contrastive_loss(z1, z2, temperature=0.2):
    batch_size = z1.shape[0]

    z = torch.cat([z1, z2], dim=0)
    similarity = torch.matmul(z, z.T) / temperature

    mask = torch.eye(
        2 * batch_size, device=z.device, dtype=torch.bool
    )
    similarity = similarity.masked_fill(mask, -1e9)

    targets = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=z.device),
        torch.arange(batch_size, device=z.device)
    ])

    return F.cross_entropy(similarity, targets)


encoder = ECGTransformer().to(device)
projector = ProjectionHead().to(device)

optimizer = torch.optim.AdamW(
    list(encoder.parameters()) + list(projector.parameters()),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

print("\nStarting self-supervised pretraining...")

for epoch in range(EPOCHS):
    encoder.train()
    projector.train()

    total_loss = 0

    for (ecg,) in loader:
        ecg = ecg.to(device)

        view1 = augment_ecg(ecg)
        view2 = augment_ecg(ecg)

        features1, _ = encoder.encode(view1)
        features2, _ = encoder.encode(view2)

        z1 = projector(features1)
        z2 = projector(features2)

        loss = contrastive_loss(z1, z2, TEMPERATURE)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Contrastive Loss: {avg_loss:.4f}"
    )

torch.save(encoder.state_dict(), OUTPUT_PATH)

print("\nPretraining complete!")
print("Saved:", OUTPUT_PATH)