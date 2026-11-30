from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

print("=== AFO (full pool) ===")
metrics_afo = model.val(data="/home/ps6253/afo_data.yaml", split="val")
print("AFO mAP50:", metrics_afo.box.map50)

print("=== SeaDronesSee - val split ===")
metrics_sds_val = model.val(data="/home/ps6253/sds_data.yaml", split="val")
print("SDS val mAP50:", metrics_sds_val.box.map50)

print("=== SeaDronesSee - train split (second eval subset) ===")
metrics_sds_train = model.val(data="/home/ps6253/sds_data.yaml", split="train")
print("SDS train mAP50:", metrics_sds_train.box.map50)
