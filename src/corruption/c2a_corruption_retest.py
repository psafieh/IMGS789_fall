import os
import random
import cv2
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from ultralytics import YOLO

C2A_TEST_IMAGES = Path("/home/ps6253/c2a/C2A_Dataset/new_dataset3/test/images")
C2A_TEST_LABELS = Path("/home/ps6253/c2a/C2A_Dataset/new_dataset3/test/labels")

WORK_DIR = Path("/home/ps6253/c2a_corrupted_eval")
AUG_IMAGES = WORK_DIR / "test" / "images"
AUG_LABELS = WORK_DIR / "test" / "labels"

SEED = 42

CLEAN_C2A_YAML = "/home/ps6253/yolo_uniform_robust/configs/clean_eval.yaml"

MODELS = {
    "zero_shot": "/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt",
    "afo_finetuned": "/home/ps6253/finetune_runs/afo_finetune_v1/weights/best.pt",
    "sds_finetuned": "/home/ps6253/finetune_runs/sds_finetune_v1-2/weights/best.pt",
    "combined_finetuned": "/home/ps6253/finetune_runs/combined_finetune_v1-2/weights/best.pt",
    "mixed_finetuned": "/home/ps6253/finetune_runs/mixed_finetune_v2/weights/best.pt",
    "synbase_finetuned": "/home/ps6253/synbase_uniform_robust/models/synbase_uniform_robust/weights/best.pt",
}


def apply_haze(image, severity):
    t = {1: 0.85, 2: 0.5, 3: 0.15}[severity]
    A = np.array([210, 210, 210], dtype=np.float32)
    img_f = image.astype(np.float32)
    return np.clip(img_f * t + A * (1 - t), 0, 255).astype(np.uint8)


def apply_low_contrast(image, severity):
    alpha = {1: 0.6, 2: 0.35, 3: 0.15}[severity]
    midpoint = 128.0
    img_f = image.astype(np.float32)
    return np.clip(midpoint + alpha * (img_f - midpoint), 0, 255).astype(np.uint8)


def apply_sun_glint(image, severity, seed=42):
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    n_patches = {1: 3, 2: 6, 3: 12}[severity]
    intensity = {1: 0.4, 2: 0.7, 3: 1.0}[severity]
    sigma_frac = {1: 0.06, 2: 0.09, 3: 0.12}[severity]
    glint_mask = np.zeros((h, w), dtype=np.float32)
    sigma_px = sigma_frac * min(h, w)
    for _ in range(n_patches):
        cx = rng.integers(0, w)
        cy = rng.integers(0, h)
        ys, xs = np.ogrid[:h, :w]
        gauss = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma_px ** 2))
        glint_mask += gauss
    if glint_mask.max() > 0:
        glint_mask /= glint_mask.max()
    glint_mask *= intensity
    glint_mask_3ch = glint_mask[:, :, np.newaxis]
    img_f = image.astype(np.float32) / 255.0
    glinted = img_f + glint_mask_3ch * (1.0 - img_f)
    return np.clip(glinted * 255, 0, 255).astype(np.uint8)


CORRUPTION_FNS = {
    "haze": apply_haze,
    "low_contrast": apply_low_contrast,
    "sun_glint": apply_sun_glint,
}

UNIFORM_OPTIONS = (
    [("clean", 0)] * 6 +
    [("haze", 1)] * 5 +
    [("haze", 2)] * 5 +
    [("haze", 3)] * 5 +
    [("low_contrast", 1)] * 5 +
    [("low_contrast", 2)] * 5 +
    [("low_contrast", 3)] * 5 +
    [("sun_glint", 1)] * 4 +
    [("sun_glint", 2)] * 4 +
    [("sun_glint", 3)] * 4
)


def build_corrupted_test_set():
    AUG_IMAGES.mkdir(parents=True, exist_ok=True)
    if not AUG_LABELS.exists():
        AUG_LABELS.symlink_to(C2A_TEST_LABELS)

    random.seed(SEED)
    np.random.seed(SEED)

    test_files = sorted(os.listdir(C2A_TEST_IMAGES))
    log = []

    print(f"Generating corrupted C2A test set ({len(test_files)} images)...")
    for fname in tqdm(test_files, desc="Corrupting"):
        src = C2A_TEST_IMAGES / fname
        img_bgr = cv2.imread(str(src))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        corruption, severity = random.choice(UNIFORM_OPTIONS)
        out = img_rgb if corruption == "clean" else CORRUPTION_FNS[corruption](img_rgb, severity)
        cv2.imwrite(str(AUG_IMAGES / fname), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        log.append({"file": fname, "corruption": corruption, "severity": severity})

    log_df = pd.DataFrame(log)
    log_df.to_csv(WORK_DIR / "corruption_assignments.csv", index=False)
    print(log_df.groupby(["corruption", "severity"]).size().rename("count").to_string())

    data_yaml = {
        "path": str(WORK_DIR),
        "train": "test/images",
        "val": "test/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "human"},
    }
    yaml_path = WORK_DIR / "c2a_corrupted_test.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"YAML written: {yaml_path}")
    return str(yaml_path)


def evaluate_all(corrupted_yaml_path):
    results = []
    for model_name, model_path in MODELS.items():
        model = YOLO(model_path)

        clean_metrics = model.val(data=CLEAN_C2A_YAML, split="test")
        clean_map50 = float(clean_metrics.box.map50)

        corrupted_metrics = model.val(data=corrupted_yaml_path, split="test")
        corrupted_map50 = float(corrupted_metrics.box.map50)

        retention_pct = 100.0 * corrupted_map50 / clean_map50 if clean_map50 > 0 else None

        results.append({
            "model": model_name,
            "c2a_clean_map50": clean_map50,
            "c2a_corrupted_map50": corrupted_map50,
            "retention_pct": retention_pct,
        })
        print(model_name, "clean:", clean_map50, "corrupted:", corrupted_map50, "retention_pct:", retention_pct)

    df = pd.DataFrame(results)
    out_path = WORK_DIR / "corruption_retention_results.csv"
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"Results written: {out_path}")


if __name__ == "__main__":
    corrupted_yaml = build_corrupted_test_set()
    evaluate_all(corrupted_yaml)