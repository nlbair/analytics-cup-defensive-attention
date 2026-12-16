import pandas as pd
import _common
from attention import config as C
from attention import viz

C.ensure_dirs()
r = pd.read_parquet(C.WORK_DIR / "runs.parquet").set_index(["match_id", "event_id"]).loc[("1925299", "1_370")]
out = viz.render_goal_clip("1925299", r, shot_frame=44300, out_path=C.FIG_DIR / "williams_goal.gif", view=(-36, 3, 20),
                           title="Perth Glory 1-0 | 68:21 | the only goal of the match", goal_label="GOAL  |  Perth Glory 1-0, the only goal of the match")
print("saved", out)
