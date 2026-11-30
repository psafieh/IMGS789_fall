from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

metrics_afo = model.val(data="/home/ps6253/afo_data.yaml", split="val")
print("AFO mAP50:", metrics_afo.box.map50)
