from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

metrics_sparse = model.val(data="/home/ps6253/afo_sparse.yaml", split="val")
print("AFO sparse mAP50:", metrics_sparse.box.map50)

metrics_crowd = model.val(data="/home/ps6253/afo_crowd.yaml", split="val")
print("AFO crowd mAP50:", metrics_crowd.box.map50)
