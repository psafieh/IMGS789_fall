import os
import cv2
import numpy as np
from pathlib import Path

TEST_IMAGES = Path("/home/ps6253/synbase/images/test")
TEST_LABELS = Path("/home/ps6253/synbase/labels/test")
OUT_ROOT    = Path("/home/ps6253/synbase_corruption_eval/corrupted_test_sets")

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

SEVERITIES = [1, 2, 3]
files = sorted(os.listdir(TEST_IMAGES))

def build_corrupted_test_set(corruption_name, severity, out_dir):
    out_dir = Path(out_dir)
    img_out = out_dir / "images"
    lab_out = out_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    if not lab_out.exists():
        lab_out.symlink_to(TEST_LABELS)
    for fname in files:
        src       = TEST_IMAGES / fname
        img       = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
        corrupted = CORRUPTION_FNS[corruption_name](img, severity)
        cv2.imwrite(str(img_out / fname), cv2.cvtColor(corrupted, cv2.COLOR_RGB2BGR))
    print(corruption_name, severity, "done:", len(files), "images ->", img_out)

for name in CORRUPTION_FNS:
    for s in SEVERITIES:
        out_dir = OUT_ROOT / f"{name}_s{s}"
        build_corrupted_test_set(name, s, out_dir)

print("All corrupted SynBASe test sets built.")
