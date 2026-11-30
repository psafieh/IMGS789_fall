from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

metrics_val = model.val(data="/home/ps6253/synbase_data.yaml", split="val")
print("SynBASe val mAP50:", metrics_val.box.map50)

metrics_test = model.val(data="/home/ps6253/synbase_data.yaml", split="test")
print("SynBASe test mAP50:", metrics_test.box.map50)
