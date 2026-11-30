import json
data = json.load(open('sds_annotations/annotations/instances_val.json'))
print('categories:', data['categories'])
print('num images:', len(data['images']))
print('num annotations:', len(data['annotations']))
print('sample image entry:', data['images'][0])
print('sample annotation entry:', data['annotations'][0])

