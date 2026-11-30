from ultralytics import YOLO

BASELINE = "/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt"

model = YOLO(BASELINE)

results = model.train(
    data="/home/ps6253/mixed_finetune_data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    patience=15,
    name="mixed_finetune_v2",
    project="/home/ps6253/finetune_runs",
)

print("Training complete.")
