import pathlib

LABELS_DIR = pathlib.Path("afo_dataset/PART_1/PART_1/human_only")
IMAGES_DIR = pathlib.Path("/home/ps6253/afo_dataset/PART_1/PART_1/images")
THRESHOLD = 10

sparse_paths = []
crowd_paths = []
missing = 0

for label_file in LABELS_DIR.glob("*.txt"):
    count = len(label_file.read_text().splitlines())
    stem = label_file.stem
    img_path = None
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = IMAGES_DIR / (stem + ext)
        if candidate.exists():
            img_path = candidate
            break
    if img_path is None:
        missing += 1
        continue
    if count > THRESHOLD:
        crowd_paths.append(str(img_path))
    else:
        sparse_paths.append(str(img_path))

with open("sparse_images.txt", "w") as f:
    f.write("\n".join(sparse_paths) + "\n")

with open("crowd_images.txt", "w") as f:
    f.write("\n".join(crowd_paths) + "\n")

print("sparse images:", len(sparse_paths))
print("crowd images:", len(crowd_paths))
print("missing images:", missing)
