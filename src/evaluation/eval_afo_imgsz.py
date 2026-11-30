from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

for size in [640, 1280, 1920]:
    metrics = model.val(data="/home/ps6253/afo_sparse.yaml", split="val", imgsz=size)
    print("imgsz", size, "AFO sparse mAP50:", metrics.box.map50)
