import os
import shutil
from pathlib import Path

SOURCES = {
    "afo": "/home/ps6253/afo_finetune/images/test",
    "sds": "/home/ps6253/sds_finetune/images/test",
    "synbase": "/home/ps6253/synbase/images/test",
    "c2a": "/home/ps6253/c2a/C2A_Dataset/new_dataset3/test/images",
}

OUT = Path("/home/ps6253/presentation_samples")
N_CANDIDATES = 6

for tag, folder in SOURCES.items():
    folder = Path(folder)
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        print(tag, "- folder not found:", folder)
        continue
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        print(tag, "- no image files found in", folder)
        continue
    step = max(1, len(files) // N_CANDIDATES)
    picks = files[::step][:N_CANDIDATES]
    for fname in picks:
        shutil.copy(folder / fname, out_dir / fname)
    print(tag, "-", len(picks), "candidates copied to", out_dir)

print("Done. Browse", OUT, "and pick your favorite from each subfolder.")