"""Build an external AF-vs-normal test set from the MIT-BIH Arrhythmia Database.

- Rhythm annotations ('+' events in the .atr files) mark where each rhythm starts.
- Non-overlapping 10-second windows lying entirely inside a normal sinus rhythm '(N'
  segment (label 0) or an atrial fibrillation '(AFIB' segment (label 1) are kept.
- Each window is resampled 360 Hz -> 100 Hz (3,600 -> 1,000 samples) to match PTB-XL.
- MIT-BIH has 2 leads (usually MLII and V1). They are placed in the matching slots of the
  12-lead layout used by the models (MLII -> lead II, V1..V6 -> V1..V6); the other leads
  are zero. Each lead is z-scored like PTB-XL.
- At most MAX_PER_RECORD_CLASS windows per record and class, so no single patient dominates.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

RAW_DIR = Path("data/raw/mitdb")
OUTPUT = Path("data/processed/mitbih.npz")
SUMMARY = Path("results/mitbih_dataset_summary.json")

TARGET_RATE = 100
WINDOW_SECONDS = 10
TARGET_LENGTH = TARGET_RATE * WINDOW_SECONDS
MAX_PER_RECORD_CLASS = 100
SEED = 42

RHYTHM_LABELS = {"(N": 0, "(AFIB": 1}

# PTB-XL lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
LEAD_SLOTS = {
    "MLII": 1, "II": 1,
    "V1": 6, "V2": 7, "V3": 8, "V4": 9, "V5": 10, "V6": 11,
}

rng = np.random.default_rng(SEED)


def rhythm_segments(annotation, signal_length):
    """List of (start, end, rhythm) from the rhythm-change annotations."""
    starts = []

    for sample, symbol, aux in zip(annotation.sample, annotation.symbol, annotation.aux_note):
        if symbol == "+" and aux:
            starts.append((int(sample), aux.strip("\x00").strip()))

    segments = []

    for i, (start, rhythm) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else signal_length
        segments.append((start, end, rhythm))

    return segments


def to_12_lead(window, signal_names, fs):
    """(samples, n_leads) at fs -> (12, 1000) at 100 Hz, z-scored, unused leads zero."""
    ratio = Fraction(TARGET_RATE, int(fs)).limit_denominator(1000)

    out = np.zeros((12, TARGET_LENGTH), dtype=np.float32)
    used = []

    for lead_index, name in enumerate(signal_names):
        slot = LEAD_SLOTS.get(name)

        if slot is None or slot in used:
            continue

        lead = resample_poly(window[:, lead_index], ratio.numerator, ratio.denominator)
        lead = np.nan_to_num(lead[:TARGET_LENGTH])

        if len(lead) < TARGET_LENGTH:
            lead = np.pad(lead, (0, TARGET_LENGTH - len(lead)))

        lead = (lead - lead.mean()) / max(lead.std(), 1e-6)
        out[slot] = lead
        used.append(slot)

    return out, used


X, y, record_ids = [], [], []
summary = {}

records = sorted(p.stem for p in RAW_DIR.glob("*.hea"))

if not records:
    raise SystemExit(f"No records in {RAW_DIR}. Run src/download_mitbih.py first.")

for record_name in records:
    record = wfdb.rdrecord(str(RAW_DIR / record_name))
    annotation = wfdb.rdann(str(RAW_DIR / record_name), "atr")

    fs = record.fs
    window_length = int(WINDOW_SECONDS * fs)
    signal = record.p_signal

    windows = {0: [], 1: []}

    for start, end, rhythm in rhythm_segments(annotation, len(signal)):
        label = RHYTHM_LABELS.get(rhythm)

        if label is None:
            continue

        for w_start in range(start, end - window_length + 1, window_length):
            windows[label].append(w_start)

    counts = {}

    for label, starts in windows.items():
        if len(starts) > MAX_PER_RECORD_CLASS:
            starts = sorted(rng.choice(starts, MAX_PER_RECORD_CLASS, replace=False))

        for w_start in starts:
            segment = signal[w_start:w_start + window_length]
            ecg, used = to_12_lead(segment, record.sig_name, fs)

            X.append(ecg)
            y.append(label)
            record_ids.append(record_name)

        counts["normal" if label == 0 else "af"] = len(starts)

    summary[record_name] = {"leads": record.sig_name, **counts}

X = np.stack(X).astype(np.float32)
y = np.array(y, dtype=np.int64)
record_ids = np.array(record_ids)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
SUMMARY.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(OUTPUT, X=X, y=y, record=record_ids)

af_records = sorted({r for r, label in zip(record_ids, y) if label == 1})

overall = {
    "windows": int(len(y)),
    "normal_windows": int((y == 0).sum()),
    "af_windows": int((y == 1).sum()),
    "af_prevalence": float(y.mean()),
    "records_total": len(records),
    "records_with_af_windows": af_records,
}

with open(SUMMARY, "w") as f:
    json.dump({"overall": overall, "per_record": summary}, f, indent=2)

print(json.dumps(overall, indent=2))
print("Saved", OUTPUT, "and", SUMMARY)
