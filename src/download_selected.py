import time
import pandas as pd
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
OUTPUT = Path("data/raw/ecg_100hz")

N_EXTRA = 4000      # extra unlabeled recordings for SSL pretraining
POOL_SEED = 42

selected = pd.read_csv("data/processed/ecg_labels.csv")
database = pd.read_csv("data/raw/ptbxl_database.csv")

# Unlabeled pretraining pool: folds 1-8 only, excluding the selected recordings.
# Diagnostic labels are not used and not saved.
pool = database[database["strat_fold"] <= 8]
pool = pool[~pool["filename_lr"].isin(selected["filename_lr"])]
pool = pool.sample(n=min(N_EXTRA, len(pool)), random_state=POOL_SEED)

pool[["ecg_id", "filename_lr", "strat_fold"]].to_csv(
    "data/processed/ssl_pool.csv", index=False
)

record_paths = list(selected["filename_lr"]) + list(pool["filename_lr"])

tasks = []

for record_path in record_paths:
    for ext in ["hea", "dat"]:
        tasks.append(f"{record_path}.{ext}")


def download(path):
    destination = OUTPUT / path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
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

print(f"Selected recordings: {len(selected)}")
print(f"Extra unlabeled pool: {len(pool)} (folds 1-8 only)")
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

print("Saved data/processed/ssl_pool.csv")