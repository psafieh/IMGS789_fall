import pathlib

BASE = pathlib.Path("afo_dataset")
PARTS = ["PART_1", "PART_2", "PART_3"]
HUMAN_CLASS = "0"

for part in PARTS:
    part_dir = BASE / part / part
    src_dir = part_dir / "6categories"
    dst_dir = part_dir / "human_only"
    if not src_dir.exists():
        print(part, "skipped, no 6categories folder found")
        continue
    dst_dir.mkdir(exist_ok=True)
    count_files = 0
    count_boxes = 0
    for label_file in sorted(src_dir.glob("*.txt")):
        lines = label_file.read_text().splitlines()
        human_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.split()[0] == HUMAN_CLASS:
                human_lines.append(line)
        out_file = dst_dir / label_file.name
        out_text = "\n".join(human_lines)
        if human_lines:
            out_text += "\n"
        out_file.write_text(out_text)
        count_files += 1
        count_boxes += len(human_lines)
    print(part, "processed", count_files, "label files, kept", count_boxes, "human boxes")
