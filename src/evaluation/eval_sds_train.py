from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

metrics_sds_train = model.val(data="/home/ps6253/sds_data.yaml", split="train")
print("SDS train mAP50:", metrics_sds_train.box.map50)
