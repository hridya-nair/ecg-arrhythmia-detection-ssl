"""Download the MIT-BIH Arrhythmia Database (48 two-lead, 30-minute recordings, 360 Hz)
from PhysioNet. Used only as an external test set; nothing is trained on it."""

from pathlib import Path

import wfdb

OUTPUT = Path("data/raw/mitdb")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Downloading MIT-BIH Arrhythmia Database to", OUTPUT)
wfdb.dl_database("mitdb", dl_dir=str(OUTPUT))

records = sorted(p.stem for p in OUTPUT.glob("*.hea"))
print(f"Downloaded {len(records)} records")
