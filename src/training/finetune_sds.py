from ultralytics import YOLO

BASELINE = "/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt"

model = YOLO(BASELINE)

results = model.train(
    data="/home/ps6253/sds_finetune_data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    patience=15,
    name="sds_finetune_v1",
    project="/home/ps6253/finetune_runs",
)

metrics = model.val(data="/home/ps6253/sds_finetune_data.yaml", split="val")
print("SDS finetune held-out test mAP50:", metrics.box.map50)
print("SDS finetune held-out test mAP50-95:", metrics.box.map)
