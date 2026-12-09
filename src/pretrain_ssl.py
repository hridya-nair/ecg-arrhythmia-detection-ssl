"""Self-supervised pretraining of the ECG Transformer.

Defaults reproduce SSL v2 (SimCLR, 4,000-recording pool + 800 training waveforms):
    python src/pretrain_ssl.py

SSL v3 (SimCLR, all of folds 1-8; only the data changes vs v2):
    python src/pretrain_ssl.py --pool full --output models/ssl_pretrained_v3.pth

TS2Vec-style (hierarchical timestamp + instance contrast, all of folds 1-8):
    python src/pretrain_ssl.py --method ts2vec --pool full --output models/ssl_pretrained_ts2vec.pth
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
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


parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["simclr", "ts2vec"], default="simclr")
parser.add_argument("--pool", choices=["small", "full"], default="small",
                    help="small = 4,000-recording v2 pool; full = all of folds 1-8")
parser.add_argument("--output", default="models/ssl_pretrained_v2.pth")
parser.add_argument("--epochs", type=int, default=40)
args = parser.parse_args()

# Configuration (same as v2 unless set on the command line)
SEED = 42
BATCH_SIZE = 64
EPOCHS = args.epochs
LEARNING_RATE = 1e-3
TEMPERATURE = 0.2
SAMPLE_RATE = 100
MAX_SHIFT = 200          # samples (2 seconds)
LEAD_DROPOUT_PROB = 0.15
TS2VEC_MASK_KEEP = 0.5   # TS2Vec: each timestamp (patch) kept with probability 0.5
TS2VEC_ALPHA = 0.5       # weight of instance vs temporal contrast

RAW_DIR = Path("data/raw/ecg_100hz")
POOL_CSV = Path(
    "data/processed/ssl_pool.csv" if args.pool == "small"
    else "data/processed/ssl_pool_full.csv"
)
POOL_CACHE = POOL_CSV.with_suffix(".npy")
OUTPUT_PATH = args.output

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
print(f"Method: {args.method}   Pool: {args.pool} ({POOL_CSV})   Output: {OUTPUT_PATH}")


def load_pool():
    """Load the unlabeled pool (folds 1-8 only), normalized per recording and
    lead (z-score)."""

    if POOL_CACHE.exists():
        print("Loading cached pool:", POOL_CACHE)
        return np.load(POOL_CACHE)

    pool = pd.read_csv(POOL_CSV)
    signals = []
    skipped = 0

    for path in tqdm(pool["filename_lr"], desc="Reading pool"):
        try:
            record = wfdb.rdrecord(str(RAW_DIR / path))
        except Exception:
            skipped += 1
            continue

        ecg = np.nan_to_num(record.p_signal.T.astype(np.float32))

        if ecg.shape != (12, 1000):
            skipped += 1
            continue

        mean = ecg.mean(axis=1, keepdims=True)
        std = ecg.std(axis=1, keepdims=True)
        signals.append((ecg - mean) / (std + 1e-8))

    if skipped:
        print(f"Skipped {skipped} unreadable or unexpected-shape recordings")

    signals = np.stack(signals).astype(np.float32)
    np.save(POOL_CACHE, signals)

    return signals


pool_X = load_pool()
train_X = np.load("data/processed/train.npz")["X"].astype(np.float32)

# Pretraining uses waveforms only; no diagnostic labels are loaded here.
X = torch.from_numpy(np.concatenate([pool_X, train_X], axis=0))
del pool_X

print("Training-split recordings: ", len(train_X))
print("Total pretraining set:     ", tuple(X.shape))

loader = DataLoader(
    TensorDataset(X),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)


def augment_ecg(x, shifts=None):
    """ECG-specific augmentations. If `shifts` is given, that time shift is used
    (TS2Vec needs both views aligned in time); otherwise a random one is drawn."""
    batch_size, channels, length = x.shape
    dev = x.device

    positions = torch.arange(length, device=dev).view(1, 1, length)

    # 1. Circular time shift (keeps RR spacing except at the seam)
    if shifts is None:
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


# ---------------- SimCLR ----------------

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
    """NT-Xent loss (SimCLR)."""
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


# ---------------- TS2Vec-style ----------------
# Follows the hierarchical contrastive loss of TS2Vec (Yue et al., AAAI 2022):
# - instance contrast: at each timestamp, the same recording's two views are positives,
#   other recordings in the batch at that timestamp are negatives;
# - temporal contrast: within one recording, the same timestamp in the two views is
#   the positive, other timestamps are negatives;
# - repeated after max-pooling along time (50 -> 25 -> 12 -> 6 -> 3 -> 1 patches).

def _off_diagonal_log_softmax(sim):
    """-log_softmax over each row of `sim` with the diagonal (self-similarity) removed.
    Input (..., N, N) -> output (..., N, N - 1)."""
    logits = torch.tril(sim, diagonal=-1)[..., :-1]
    logits = logits + torch.triu(sim, diagonal=1)[..., 1:]
    return -F.log_softmax(logits, dim=-1)


def instance_contrastive_loss(z1, z2):
    batch_size = z1.size(0)

    if batch_size == 1:
        return z1.new_tensor(0.0)

    z = torch.cat([z1, z2], dim=0).transpose(0, 1)      # T x 2B x D
    logits = _off_diagonal_log_softmax(torch.matmul(z, z.transpose(1, 2)))

    i = torch.arange(batch_size, device=z1.device)
    return (logits[:, i, batch_size + i - 1].mean() + logits[:, batch_size + i, i].mean()) / 2


def temporal_contrastive_loss(z1, z2):
    steps = z1.size(1)

    if steps == 1:
        return z1.new_tensor(0.0)

    z = torch.cat([z1, z2], dim=1)                       # B x 2T x D
    logits = _off_diagonal_log_softmax(torch.matmul(z, z.transpose(1, 2)))

    t = torch.arange(steps, device=z1.device)
    return (logits[:, t, steps + t - 1].mean() + logits[:, steps + t, t].mean()) / 2


def hierarchical_contrastive_loss(z1, z2, alpha=TS2VEC_ALPHA):
    loss = 0.0
    depth = 0

    while z1.size(1) > 1:
        loss = loss + alpha * instance_contrastive_loss(z1, z2)
        loss = loss + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        depth += 1

        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    loss = loss + alpha * instance_contrastive_loss(z1, z2)
    depth += 1

    return loss / depth


# ---------------- Training ----------------

encoder = ECGTransformer().to(device)
parameters = list(encoder.parameters())

if args.method == "simclr":
    projector = ProjectionHead().to(device)
    parameters += list(projector.parameters())

optimizer = torch.optim.AdamW(
    parameters,
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

num_patches = encoder.position_embedding.shape[1]

print(f"\nStarting self-supervised pretraining ({args.method})...")

for epoch in range(EPOCHS):
    encoder.train()

    if args.method == "simclr":
        projector.train()

    total_loss = 0

    for (ecg,) in loader:
        ecg = ecg.to(device)

        if args.method == "simclr":
            view1 = augment_ecg(ecg)
            view2 = augment_ecg(ecg)

            features1, _ = encoder.encode(view1)
            features2, _ = encoder.encode(view2)

            loss = contrastive_loss(projector(features1), projector(features2), TEMPERATURE)

        else:
            # Same time shift for both views so patch t means the same moment in both
            shifts = torch.randint(
                -MAX_SHIFT, MAX_SHIFT + 1, (ecg.size(0), 1, 1), device=device
            )
            view1 = augment_ecg(ecg, shifts)
            view2 = augment_ecg(ecg, shifts)

            mask1 = torch.bernoulli(
                torch.full((ecg.size(0), num_patches), TS2VEC_MASK_KEEP, device=device)
            )
            mask2 = torch.bernoulli(
                torch.full((ecg.size(0), num_patches), TS2VEC_MASK_KEEP, device=device)
            )

            tokens1, _ = encoder.encode_tokens(view1, patch_mask=mask1)
            tokens2, _ = encoder.encode_tokens(view2, patch_mask=mask2)

            loss = hierarchical_contrastive_loss(tokens1, tokens2)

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
