from ultralytics import YOLO

model = YOLO("/home/ps6253/yolo_uniform_robust/models/yolo11x_uniform_robust/weights/best.pt")

for iou_thresh in [0.5, 0.7, 0.9]:
    metrics = model.val(data="/home/ps6253/afo_crowd.yaml", split="val", iou=iou_thresh)
    print("NMS iou", iou_thresh, "AFO crowd mAP50:", metrics.box.map50)
