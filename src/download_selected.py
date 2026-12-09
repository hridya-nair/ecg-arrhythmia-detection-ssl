import time
import pandas as pd
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
OUTPUT = Path("data/raw/ecg_100hz")

N_EXTRA = 4000      # size of the original (v2) unlabeled pool
POOL_SEED = 42

selected = pd.read_csv("data/processed/ecg_labels.csv")
database = pd.read_csv("data/raw/ptbxl_database.csv")

# Unlabeled pretraining pools: folds 1-8 only, excluding the selected recordings.
# Folds 9 and 10 (validation/test) are never used for pretraining.
# Diagnostic labels are not used and not saved.
candidates = database[database["strat_fold"] <= 8]
candidates = candidates[~candidates["filename_lr"].isin(selected["filename_lr"])]

# v2 pool: the same 4,000-recording random sample as before (identical filter and seed)
pool_small = candidates.sample(n=min(N_EXTRA, len(candidates)), random_state=POOL_SEED)

# Full pool: every remaining recording in folds 1-8
pool_full = candidates

pool_small[["ecg_id", "filename_lr", "strat_fold"]].to_csv(
    "data/processed/ssl_pool.csv", index=False
)
pool_full[["ecg_id", "filename_lr", "strat_fold"]].to_csv(
    "data/processed/ssl_pool_full.csv", index=False
)

# The full pool contains the small pool, so downloading it covers both
record_paths = list(selected["filename_lr"]) + list(pool_full["filename_lr"])

tasks = []

for record_path in record_paths:
    for ext in ["hea", "dat"]:
        tasks.append(f"{record_path}.{ext}")


def download(path):
    destination = OUTPUT / path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        return True

    last_error = None

    for attempt in range(3):
        try:
            urllib.request.urlretrieve(BASE_URL + path, destination)
            return True
        except Exception as e:
            last_error = e

            if destination.exists():
                destination.unlink()

            time.sleep(2 * (attempt + 1))

    raise last_error


failed = []

print(f"Selected (labeled) recordings: {len(selected)}")
print(f"v2 unlabeled pool:   {len(pool_small)} (folds 1-8 only)")
print(f"Full unlabeled pool: {len(pool_full)} (all of folds 1-8 except selected)")
print(f"Checking/downloading {len(tasks)} files...")

with ThreadPoolExecutor(max_workers=12) as executor:
    futures = {executor.submit(download, p): p for p in tasks}

    for future in tqdm(as_completed(futures), total=len(tasks)):
        try:
            future.result()
        except Exception as e:
            failed.append((futures[future], str(e)))

print("\nTotal files:", len(tasks))
print("Failed files:", len(failed))

if failed:
    print(failed[:10])
    print("Re-run this script to retry the failed files.")

print("Saved data/processed/ssl_pool.csv and data/processed/ssl_pool_full.csv")
