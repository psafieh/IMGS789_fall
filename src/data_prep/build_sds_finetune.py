import os

BASE = "/home/ps6253"
IMG_TRAIN = os.path.join(BASE, "sds_images", "images", "train")
IMG_VAL = os.path.join(BASE, "sds_images", "images", "val")
LBL_TRAIN = os.path.join(BASE, "sds_images", "labels", "train")
LBL_VAL = os.path.join(BASE, "sds_images", "labels", "val")

OUT = os.path.join(BASE, "sds_finetune")

def load_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

adapt_files = load_list(os.path.join(BASE, "sds_adapt_filenames.txt"))
test_files = load_list(os.path.join(BASE, "sds_test_filenames.txt"))

def find_image(fname):
    for d in (IMG_TRAIN, IMG_VAL):
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None

def label_dir_for(img_dir):
    if img_dir == IMG_TRAIN:
        return LBL_TRAIN
    if img_dir == IMG_VAL:
        return LBL_VAL
    return None

def build_split(filenames, split_name):
    img_out = os.path.join(OUT, "images", split_name)
    lbl_out = os.path.join(OUT, "labels", split_name)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    linked = 0
    missing_image = 0
    empty_label = 0

    for fname in filenames:
        img_path = find_image(fname)
        if img_path is None:
            missing_image += 1
            continue

        img_dir = os.path.dirname(img_path)
        base = os.path.splitext(os.path.basename(img_path))[0]

        img_link = os.path.join(img_out, os.path.basename(img_path))
        if not os.path.exists(img_link):
            os.symlink(img_path, img_link)

        lbl_dir = label_dir_for(img_dir)
        lbl_path = os.path.join(lbl_dir, base + ".txt") if lbl_dir else None
        lbl_link = os.path.join(lbl_out, base + ".txt")

        if lbl_path and os.path.exists(lbl_path):
            if not os.path.exists(lbl_link):
                os.symlink(lbl_path, lbl_link)
        else:
            empty_label += 1
            if not os.path.exists(lbl_link):
                open(lbl_link, "w").close()

        linked += 1

    print(split_name, "- linked:", linked, "missing image:", missing_image, "no-annotation (empty label):", empty_label)

build_split(adapt_files, "adapt")
build_split(test_files, "test")
