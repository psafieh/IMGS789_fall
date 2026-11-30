import json

train_data = json.load(open("sds_annotations/annotations/instances_train.json"))
val_data = json.load(open("sds_annotations/annotations/instances_val.json"))

all_images = train_data["images"] + val_data["images"]

def group_key(img):
    source = img.get("source") or {}
    video = source.get("video")
    if video is not None:
        return video
    drone = source.get("drone", "unknown")
    folder = source.get("folder_name", "unknown")
    return drone + "_" + folder

groups = {}
for img in all_images:
    key = group_key(img)
    groups.setdefault(key, []).append(img)

group_list = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)

adapt_images = []
test_images = []
adapt_count = 0
test_count = 0
target_ratio = 0.8

for key, imgs in group_list:
    if adapt_count == 0 or adapt_count / (adapt_count + test_count) < target_ratio:
        adapt_images.extend(imgs)
        adapt_count += len(imgs)
    else:
        test_images.extend(imgs)
        test_count += len(imgs)

print("total groups:", len(group_list))
print("adapt images:", adapt_count)
print("test images:", test_count)
print("adapt ratio:", adapt_count / (adapt_count + test_count))

with open("sds_adapt_filenames.txt", "w") as f:
    f.write("\n".join(img["file_name"] for img in adapt_images) + "\n")

with open("sds_test_filenames.txt", "w") as f:
    f.write("\n".join(img["file_name"] for img in test_images) + "\n")
