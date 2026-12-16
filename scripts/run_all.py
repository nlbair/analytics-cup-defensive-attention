import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for name in ["01_download_data.py", "02_build_runs.py", "03_build_gravity_samples.py", "04_build_pose_tables.py", "05_blind_side.py", "06_pose_checks.py", "07_gravity.py", "08_figures.py", "09_hero_clip.py"]:
    print(f"==> {name}", flush=True)
    subprocess.run([sys.executable, str(here / name)], check=True)
