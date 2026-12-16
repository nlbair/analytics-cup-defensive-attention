import time
import pandas as pd
import _common
from attention import config as C
from attention import pose

C.ensure_dirs()
runs = pd.read_parquet(C.WORK_DIR / "runs.parquet")
samples = pd.read_parquet(C.WORK_DIR / "gravity_samples.parquet")
orients, pairs, heads = [], [], []
for m in C.POSE_FILES:
    t0 = time.time()
    sm = samples[samples["match_id"] == m]
    o = pose.orientations(m, sorted(sm["frame"].unique()))
    orients.append(o)
    pairs.append(pose.lean_pairs(m, sm, o))
    heads.append(pose.marker_heads_at(m, runs[runs["match_id"] == m]))
    print(m, f"{time.time() - t0:.0f}s", "orientation rows", len(o), "pairs", len(pairs[-1]), "run heads", len(heads[-1]))
pd.concat(orients, ignore_index=True).to_parquet(C.WORK_DIR / "pose_orientations.parquet")
pd.concat(pairs, ignore_index=True).to_parquet(C.WORK_DIR / "lean_pairs.parquet")
pd.concat(heads, ignore_index=True).to_parquet(C.WORK_DIR / "run_heads.parquet")
