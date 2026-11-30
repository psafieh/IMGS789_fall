from ultralytics import YOLO

MODELS = {
    "sds_finetuned": "/home/ps6253/finetune_runs/sds_finetune_v1-2/weights/best.pt",
    "afo_finetuned": "/home/ps6253/finetune_runs/afo_finetune_v1/weights/best.pt",
    "synbase_finetuned": "/home/ps6253/synbase_uniform_robust/models/synbase_uniform_robust/weights/best.pt",
    "mixed_finetuned": "/home/ps6253/finetune_runs/mixed_finetune_v2/weights/best.pt",
}


DATASETS = {
    "afo_test_heldout": ("/home/ps6253/afo_finetune_data.yaml", "val"),
    "sds_test_heldout": ("/home/ps6253/sds_finetune_data.yaml", "val"),
    "synbase_test": ("/home/ps6253/synbase_data.yaml", "test"),
    "c2a_test": ("/home/ps6253/yolo_uniform_robust/configs/clean_eval.yaml", "test"),
}

for model_name, model_path in MODELS.items():
    model = YOLO(model_path)
    for dataset_name, (data_path, split) in DATASETS.items():
        metrics = model.val(data=data_path, split=split)
        print(model_name, dataset_name, "mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
