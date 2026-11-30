import json

data = json.load(open("sds_annotations/annotations/instances_train.json"))
img = data["images"][0]
print(img.keys())
print(img)
