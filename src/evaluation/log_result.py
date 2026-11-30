import csv
import os
from datetime import datetime

LOG_PATH = "/home/ps6253/results_log.csv"
FIELDS = ["timestamp", "model", "dataset", "split", "images", "instances", "precision", "recall", "map50", "map50_95", "notes"]

def log_result(model, dataset, split, metrics=None, images=None, instances=None, precision=None, recall=None, map50=None, map50_95=None, notes=""):
    if metrics is not None:
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "dataset": dataset,
        "split": split,
        "images": images,
        "instances": instances,
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "notes": notes,
    }

    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
