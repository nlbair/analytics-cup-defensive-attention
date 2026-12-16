import time
import _common
from attention import config as C
from attention import data, runs

C.ensure_dirs()
t0 = time.time()
ev = data.load_events()
r = runs.build_runs(ev)
side = ev[ev["event_type"] == "off_ball_run"][["match_id", "event_id", "attacking_side"]]
r = r.merge(side, on=["match_id", "event_id"])
r.to_parquet(C.WORK_DIR / "runs.parquet")
print(f"{len(r)} runs with a marker in {time.time() - t0:.0f}s")
