"""Hand-crafted ECG features shared by the Random Forest baseline and the
external (MIT-BIH) evaluation."""

import numpy as np

from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis


SAMPLE_RATE = 100


def extract_features(ecg):

    features = []

    # Features from all 12 leads
    for lead in ecg:

        features.extend([
            np.mean(lead),
            np.std(lead),
            np.sqrt(np.mean(lead ** 2)),
            skew(lead),
            kurtosis(lead),
            np.percentile(lead, 10),
            np.percentile(lead, 90),
            np.mean(np.abs(np.diff(lead)))
        ])

    # RR interval features from Lead II
    lead = ecg[1]

    positive, p = find_peaks(
        lead, distance=30, prominence=0.8
    )

    negative, n = find_peaks(
        -lead, distance=30, prominence=0.8
    )

    peaks = (
        positive
        if p["prominences"].sum() >= n["prominences"].sum()
        else negative
    )

    rr = np.diff(peaks) / SAMPLE_RATE

    rr = rr[(rr >= 0.3) & (rr <= 2.0)]

    if len(rr) >= 2:
        features.extend([
            np.mean(rr),
            np.std(rr),
            np.sqrt(np.mean(np.diff(rr) ** 2)),
            np.mean(np.abs(np.diff(rr)) > 0.05),
            np.median(rr)
        ])
    else:
        features.extend([0] * 5)

    return np.nan_to_num(
        np.array(features, dtype=np.float32)
    )
