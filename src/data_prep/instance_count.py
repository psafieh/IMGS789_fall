import pathlib

LABELS_DIR = pathlib.Path("afo_dataset/PART_1/PART_1/human_only")
counts = [len(f.read_text().splitlines()) for f in LABELS_DIR.glob("*.txt")]
counts.sort()
n = len(counts)
print("images:", n)
print("median instances/image:", counts[n // 2])
print("max instances/image:", counts[-1])
print("images with >10 instances:", sum(1 for c in counts if c > 10))

