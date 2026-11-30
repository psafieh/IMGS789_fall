import yaml
from pathlib import Path
from ultralytics import YOLO

CORRUPTED_ROOT = Path("/home/ps6253/synbase_corruption_eval/corrupted_test_sets")
YAML_DIR = Path("/home/ps6253/synbase_corruption_eval")
YAML_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "zero_shot": "/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt",
    "synbase_finetuned": "/home/ps6253/synbase_uniform_robust/models/synbase_uniform_robust/weights/best.pt",
}

CONDITIONS = []
for name in ["haze", "low_contrast", "sun_glint"]:
    for s in [1, 2, 3]:
        CONDITIONS.append(f"{name}_s{s}")

for model_name, model_path in MODELS.items():
    model = YOLO(model_path)
    for cond in CONDITIONS:
        data_yaml = {
            "path"  : str(CORRUPTED_ROOT / cond),
            "train" : "images",
            "val"   : "images",
            "nc"    : 1,
            "names" : {0: "swimmer"},
        }
        yaml_path = YAML_DIR / f"_tmp_{cond}.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data_yaml, f)
        metrics = model.val(data=str(yaml_path), split="val")
        print(model_name, cond, "mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
