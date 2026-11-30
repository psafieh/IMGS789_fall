import json
import os

for split in ['train', 'val']:
    os.makedirs('sds_human_only/labels/' + split, exist_ok=True)

    ann_path = 'sds_annotations/annotations/instances_' + split + '.json'
    data = json.load(open(ann_path))

    images_by_id = {img['id']: img for img in data['images']}

    boxes_by_image = {}
    for ann in data['annotations']:
        if ann['category_id'] != 1:
            continue
        boxes_by_image.setdefault(ann['image_id'], []).append(ann['bbox'])

    metadata_rows = []
    label_count = 0
    box_count = 0

    for image_id, img in images_by_id.items():
        width = img['width']
        height = img['height']
        base_name = os.path.splitext(img['file_name'])[0]
        label_path = 'sds_human_only/labels/' + split + '/' + base_name + '.txt'

        lines = []
        for bbox in boxes_by_image.get(image_id, []):
            x, y, w, h = bbox
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            norm_w = w / width
            norm_h = h / height
            lines.append('0 ' + str(x_center) + ' ' + str(y_center) + ' ' + str(norm_w) + ' ' + str(norm_h))

        with open(label_path, 'w') as f:
            f.write('\n'.join(lines))
            if lines:
                f.write('\n')

        label_count += 1
        box_count += len(lines)

        meta = img.get('meta') or {}
        metadata_rows.append({
            'image_id': image_id,
            'file_name': img['file_name'],
            'split': split,
            'altitude_m': meta.get('height_above_takeoff(meter)'),
            'gimbal_pitch_deg': meta.get('gimbal_pitch(degrees)'),
            'gimbal_heading_deg': meta.get('gimbal_heading(degrees)'),
        })

    print(split, 'processed', label_count, 'label files, kept', box_count, 'human boxes')

    with open('sds_human_only/' + split + '_metadata.json', 'w') as f:
        json.dump(metadata_rows, f)
