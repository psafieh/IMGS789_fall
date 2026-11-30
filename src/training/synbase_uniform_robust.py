import os
import random
import cv2
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from ultralytics import YOLO

DATASET_PATH = Path("/home/ps6253/synbase")
TRAIN_IMAGES = DATASET_PATH / "images" / "training"
TRAIN_LABELS = DATASET_PATH / "labels" / "training"
VAL_IMAGES   = DATASET_PATH / "images" / "validation"
TEST_IMAGES  = DATASET_PATH / "images" / "test"

BASELINE_WEIGHTS = Path("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

WORK_DIR    = Path("/home/ps6253/synbase_uniform_robust")
AUG_DIR     = WORK_DIR / "aug_train"
AUG_IMAGES  = AUG_DIR / "images"
AUG_LABELS  = AUG_DIR / "labels"
MODELS_DIR  = WORK_DIR / "models"
METRICS_DIR = WORK_DIR / "metrics"
YAML_DIR    = WORK_DIR / "configs"

for d in [AUG_IMAGES, MODELS_DIR, METRICS_DIR, YAML_DIR]:
    d.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 640
BATCH_SIZE = 8
EPOCHS     = 100
PATIENCE   = 15
DEVICE     = 0
SEED       = 42

random.seed(SEED)
np.random.seed(SEED)

def apply_haze(image, severity):
    t     = {1: 0.85, 2: 0.5, 3: 0.15}[severity]
    A     = np.array([210, 210, 210], dtype=np.float32)
    img_f = image.astype(np.float32)
    return np.clip(img_f * t + A * (1 - t), 0, 255).astype(np.uint8)

def apply_low_contrast(image, severity):
    alpha    = {1: 0.6, 2: 0.35, 3: 0.15}[severity]
    midpoint = 128.0
    img_f    = image.astype(np.float32)
    return np.clip(midpoint + alpha * (img_f - midpoint), 0, 255).astype(np.uint8)

def apply_sun_glint(image, severity, seed=42):
    rng        = np.random.default_rng(seed)
    h, w       = image.shape[:2]
    n_patches  = {1: 3,  2: 6,  3: 12}[severity]
    intensity  = {1: 0.4, 2: 0.7, 3: 1.0}[severity]
    sigma_frac = {1: 0.06, 2: 0.09, 3: 0.12}[severity]
    glint_mask = np.zeros((h, w), dtype=np.float32)
    sigma_px   = sigma_frac * min(h, w)
    for _ in range(n_patches):
        cx     = rng.integers(0, w)
        cy     = rng.integers(0, h)
        ys, xs = np.ogrid[:h, :w]
        gauss  = np.exp(-((xs - cx)**2 + (ys - cy)**2) / (2 * sigma_px**2))
        glint_mask += gauss
    if glint_mask.max() > 0:
        glint_mask /= glint_mask.max()
    glint_mask    *= intensity
    glint_mask_3ch = glint_mask[:, :, np.newaxis]
    img_f          = image.astype(np.float32) / 255.0
    glinted        = img_f + glint_mask_3ch * (1.0 - img_f)
    return np.clip(glinted * 255, 0, 255).astype(np.uint8)

CORRUPTION_FNS = {
    "haze"         : apply_haze,
    "low_contrast" : apply_low_contrast,
    "sun_glint"    : apply_sun_glint,
}

UNIFORM_OPTIONS = (
    [("clean",        0)] * 6 +
    [("haze",         1)] * 5 +
    [("haze",         2)] * 5 +
    [("haze",         3)] * 5 +
    [("low_contrast", 1)] * 5 +
    [("low_contrast", 2)] * 5 +
    [("low_contrast", 3)] * 5 +
    [("sun_glint",    1)] * 4 +
    [("sun_glint",    2)] * 4 +
    [("sun_glint",    3)] * 4
)

if not AUG_LABELS.exists():
    AUG_LABELS.symlink_to(TRAIN_LABELS)

train_files    = sorted(os.listdir(TRAIN_IMAGES))
assignment_log = []

print(f"Generating uniform augmented SynBASe set ({len(train_files)} images)...")
for fname in tqdm(train_files, desc="Augmenting"):
    src     = TRAIN_IMAGES / fname
    img_bgr = cv2.imread(str(src))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    corruption, severity = random.choice(UNIFORM_OPTIONS)
    out = img_rgb if corruption == "clean" else CORRUPTION_FNS[corruption](img_rgb, severity)
    cv2.imwrite(str(AUG_IMAGES / fname), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    assignment_log.append({"file": fname, "corruption": corruption, "severity": severity})

log_df = pd.DataFrame(assignment_log)
log_df.to_csv(METRICS_DIR / "uniform_assignments.csv", index=False)
print(log_df.groupby(["corruption", "severity"]).size().rename("count").to_string())

data_yaml = {
    "path"  : str(AUG_DIR),
    "train" : "images",
    "val"   : str(VAL_IMAGES),
    "test"  : str(TEST_IMAGES),
    "nc"    : 1,
    "names" : {0: "swimmer"},
}
yaml_path = str(YAML_DIR / "synbase_uniform_robust.yaml")
with open(yaml_path, "w") as f:
    yaml.dump(data_yaml, f, default_flow_style=False)
print(f"YAML written: {yaml_path}")

model   = YOLO(str(BASELINE_WEIGHTS))
results = model.train(
    data       = yaml_path,
    epochs     = EPOCHS,
    imgsz      = IMAGE_SIZE,
    batch      = BATCH_SIZE,
    device     = DEVICE,
    project    = str(MODELS_DIR),
    name       = "synbase_uniform_robust",
    patience   = PATIENCE,
    seed       = SEED,
    mosaic     = 1.0,
    mixup      = 0.0,
    copy_paste = 0.0,
)

print("Training complete.")
