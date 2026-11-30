from ultralytics import RTDETR

model = RTDETR("/home/ps6253/robust_chain/models/rtdetr_x_uniform_robust/weights/best.pt")

metrics_afo = model.val(data="/home/ps6253/afo_data.yaml", split="val")
print("RT-DETR AFO mAP50:", metrics_afo.box.map50)

metrics_sds_val = model.val(data="/home/ps6253/sds_data.yaml", split="val")
print("RT-DETR SDS val mAP50:", metrics_sds_val.box.map50)
