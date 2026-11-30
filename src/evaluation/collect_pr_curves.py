import shutil
from pathlib import Path

SRC_ROOT = Path("/home/ps6253/pr_curve_runs")
OUT_DIR = Path("/home/ps6253/pr_curve_collected")
OUT_DIR.mkdir(exist_ok=True)

for run_dir in sorted(SRC_ROOT.iterdir()):
    if not run_dir.is_dir():
        continue
    src = run_dir / "BoxPR_curve.png"
    if src.exists():
        dst = OUT_DIR / f"{run_dir.name}_BoxPR_curve.png"
        shutil.copy(src, dst)
        print("copied:", dst.name)

print("done")
