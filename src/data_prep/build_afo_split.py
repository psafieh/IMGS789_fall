import os

BASE = "/home/ps6253/afo_dataset/PART_1/PART_1"
LABEL_DIR = os.path.join(BASE, "human_only")
IMAGE_DIR = os.path.join(BASE, "images")

label_files = [f for f in os.listdir(LABEL_DIR) if f.endswith(".txt")]

def group_key(fname):
    base = os.path.splitext(fname)[0]
    if "_" in base:
        return base.split("_")[0]
    return base

groups = {}
for f in label_files:
    key = group_key(f)
    groups.setdefault(key, []).append(f)

group_list = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)

adapt_labels = []
test_labels = []
adapt_count = 0
test_count = 0
target_ratio = 0.8

for key, files in group_list:
    if adapt_count == 0 or adapt_count / (adapt_count + test_count) < target_ratio:
        adapt_labels.extend(files)
        adapt_count += len(files)
    else:
        test_labels.extend(files)
        test_count += len(files)

print("total groups:", len(group_list))
print("adapt images:", adapt_count)
print("test images:", test_count)
print("adapt ratio:", adapt_count / (adapt_count + test_count))

def find_image_ext(base):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        p = os.path.join(IMAGE_DIR, base + ext)
        if os.path.exists(p):
            return base + ext
    return None

def write_list(labels, path):
    missing = 0
    with open(path, "w") as f:
        for lf in labels:
            base = os.path.splitext(lf)[0]
            img_name = find_image_ext(base)
            if img_name is None:
                missing += 1
                continue
            f.write(img_name + "\n")
    return missing

missing_adapt = write_list(adapt_labels, "/home/ps6253/afo_adapt_filenames.txt")
missing_test = write_list(test_labels, "/home/ps6253/afo_test_filenames.txt")
print("adapt missing image files:", missing_adapt)
print("test missing image files:", missing_test)
