import os
import random
from pathlib import Path

random.seed(42)

SOURCES = {
    "afo": {
        "images": Path("/home/ps6253/afo_finetune/images/adapt"),
        "labels": Path("/home/ps6253/afo_finetune/labels/adapt"),
    },
    "sds": {
        "images": Path("/home/ps6253/sds_finetune/images/adapt"),
        "labels": Path("/home/ps6253/sds_finetune/labels/adapt"),
    },
    "c2a": {
        "images": Path("/home/ps6253/c2a/C2A_Dataset/new_dataset3/train/images"),
        "labels": Path("/home/ps6253/c2a/C2A_Dataset/new_dataset3/train/labels"),
    },
}

OUT = Path("/home/ps6253/mixed_finetune")
VAL_FRACTION = 0.10

pairs = []
for tag, paths in SOURCES.items():
    for fname in os.listdir(paths["images"]):
        base = os.path.splitext(fname)[0]
        img_src = paths["images"] / fname
        lbl_src = paths["labels"] / (base + ".txt")
        new_name = f"{tag}__{fname}"
        pairs.append((img_src, lbl_src, new_name, tag))

random.shuffle(pairs)
split_idx = int(len(pairs) * (1 - VAL_FRACTION))
train_pairs = pairs[:split_idx]
val_pairs = pairs[split_idx:]

def write_split(split_pairs, split_name):
    img_out = OUT / "images" / split_name
    lbl_out = OUT / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    missing_label = 0
    counts = {}
    for img_src, lbl_src, new_name, tag in split_pairs:
        counts[tag] = counts.get(tag, 0) + 1
        new_base = os.path.splitext(new_name)[0]
        img_link = img_out / new_name
        if not img_link.exists():
            os.symlink(img_src, img_link)

        lbl_link = lbl_out / (new_base + ".txt")
        if lbl_src.exists():
            if not lbl_link.exists():
                os.symlink(lbl_src, lbl_link)
        else:
            missing_label += 1
            if not lbl_link.exists():
                open(lbl_link, "w").close()

    print(split_name, "- linked:", len(split_pairs), "by source:", counts, "missing label (empty created):", missing_label)

write_split(train_pairs, "train")
write_split(val_pairs, "val")
print("total:", len(pairs), "train:", len(train_pairs), "val:", len(val_pairs))
