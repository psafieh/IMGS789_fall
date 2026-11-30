import os

BASE = "/home/ps6253/afo_dataset/PART_1/PART_1"
IMAGE_DIR = os.path.join(BASE, "images")
LABEL_DIR = os.path.join(BASE, "human_only")

OUT = "/home/ps6253/afo_finetune"

def load_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

adapt_files = load_list("/home/ps6253/afo_adapt_filenames.txt")
test_files = load_list("/home/ps6253/afo_test_filenames.txt")

def build_split(filenames, split_name):
    img_out = os.path.join(OUT, "images", split_name)
    lbl_out = os.path.join(OUT, "labels", split_name)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    linked = 0
    missing_image = 0
    missing_label = 0

    for fname in filenames:
        img_path = os.path.join(IMAGE_DIR, fname)
        if not os.path.exists(img_path):
            missing_image += 1
            continue

        base = os.path.splitext(fname)[0]
        img_link = os.path.join(img_out, fname)
        if not os.path.exists(img_link):
            os.symlink(img_path, img_link)

        lbl_path = os.path.join(LABEL_DIR, base + ".txt")
        lbl_link = os.path.join(lbl_out, base + ".txt")
        if os.path.exists(lbl_path):
            if not os.path.exists(lbl_link):
                os.symlink(lbl_path, lbl_link)
        else:
            missing_label += 1
            if not os.path.exists(lbl_link):
                open(lbl_link, "w").close()

        linked += 1

    print(split_name, "- linked:", linked, "missing image:", missing_image, "missing label (empty created):", missing_label)

build_split(adapt_files, "adapt")
build_split(test_files, "test")
