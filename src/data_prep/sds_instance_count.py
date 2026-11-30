import pathlib

for split in ["train", "val"]:
    labels_dir = pathlib.Path("sds_human_only/labels/" + split)
    counts = [len(f.read_text().splitlines()) for f in labels_dir.glob("*.txt")]
    counts.sort()
    n = len(counts)
    print(split)
    print("  images:", n)
    print("  median instances/image:", counts[n // 2])
    print("  max instances/image:", counts[-1])
    print("  images with >10 instances:", sum(1 for c in counts if c > 10))
