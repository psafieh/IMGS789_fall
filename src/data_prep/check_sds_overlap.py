import json

train_data = json.load(open("sds_annotations/annotations/instances_train.json"))
val_data = json.load(open("sds_annotations/annotations/instances_val.json"))

def get_video(img):
    source = img.get("source")
    if source is None:
        return None
    return source.get("video")

train_missing = [img for img in train_data["images"] if get_video(img) is None]
val_missing = [img for img in val_data["images"] if get_video(img) is None]

print("train images missing video field:", len(train_missing))
print("val images missing video field:", len(val_missing))

if train_missing:
    print("sample missing entry (train):", train_missing[0])
if val_missing:
    print("sample missing entry (val):", val_missing[0])

train_videos = set(get_video(img) for img in train_data["images"] if get_video(img) is not None)
val_videos = set(get_video(img) for img in val_data["images"] if get_video(img) is not None)

overlap = train_videos & val_videos

print("train videos:", len(train_videos))
print("val videos:", len(val_videos))
print("overlapping videos:", len(overlap))
if overlap:
    print("overlap list:", overlap)
