import numpy as np
import pandas as pd

from . import config as C
from . import data
from .geometry import side_sign, vertex_angle

EVENT_COLUMNS = [
    "match_id", "event_id", "event_subtype", "x_start", "y_start", "delta_to_last_defensive_line_start",
    "separation_start", "speed_avg", "duration", "dangerous", "targeted", "received", "lead_to_shot", "lead_to_goal",
    "xthreat", "xpass_completion", "team_out_of_possession_phase_type", "minute_start", "second_start",
    "player_name", "team_shortname", "phase_index",
]


def _match_runs(match_id, rg):
    ro = data.roster(match_id)
    t = data.load_tracking(match_id, frames=set(rg["frame_start"]) | set(rg["frame_end"]))
    t = t.assign(team_id=t["player_id"].map(ro.team))
    ball = t.drop_duplicates("frame").set_index("frame")["ball_data"]
    by_frame = {f: g.set_index("player_id") for f, g in t.groupby("frame")}
    rows = []
    for r in rg.itertuples():
        a, e = by_frame.get(r.frame_start), by_frame.get(r.frame_end)
        if a is None or e is None or r.player_id not in a.index or r.player_id not in e.index:
            continue
        b = data.ball_xy(ball.get(r.frame_start))
        if b is None:
            continue
        s = side_sign(r.attacking_side)
        d = a[(a["team_id"] != r.team_id) & (~a.index.isin(ro.goalkeepers))]
        dist = np.hypot(d["x"] - a.at[r.player_id, "x"], d["y"] - a.at[r.player_id, "y"])
        mk = dist.idxmin()
        if mk not in e.index:
            continue
        rx0, ry0 = a.at[r.player_id, "x"] * s, a.at[r.player_id, "y"] * s
        mx0, my0 = a.at[mk, "x"] * s, a.at[mk, "y"] * s
        rx1, ry1 = e.at[r.player_id, "x"] * s, e.at[r.player_id, "y"] * s
        mx1, my1 = e.at[mk, "x"] * s, e.at[mk, "y"] * s
        rows.append(dict(
            match_id=match_id, event_id=r.event_id, frame_start=r.frame_start, frame_end=r.frame_end,
            runner_id=r.player_id, marker_id=int(mk), marker_detected=bool(a.at[mk, "is_detected"]),
            blind_angle=vertex_angle((mx0, my0), (b[0] * s, b[1] * s), (rx0, ry0)),
            rx0=rx0, ry0=ry0, mx0=mx0, my0=my0, rx1=rx1, ry1=ry1, mx1=mx1, my1=my1,
            sep0=float(dist[mk]), sep1=float(np.hypot(rx1 - mx1, ry1 - my1)),
        ))
    return rows


def build_runs(events=None):
    ev = events if events is not None else data.load_events()
    runs = ev[ev["event_type"] == "off_ball_run"]
    rows = []
    for match_id, rg in runs.groupby("match_id"):
        rows.extend(_match_runs(match_id, rg))
    out = pd.DataFrame(rows)
    out = add_outcomes(out)
    cols = [c for c in EVENT_COLUMNS if c in runs.columns]
    return out.merge(runs[cols], on=["match_id", "event_id"])


def add_outcomes(df):
    df = df.copy()
    df["blind"] = df["blind_angle"] > C.BLIND_ANGLE_DEG
    df["marker_goal_side0"] = df["mx0"] > df["rx0"]
    df["marker_goal_side1"] = df["mx1"] > df["rx1"]
    df["beaten_goal_side"] = df["marker_goal_side0"] & ~df["marker_goal_side1"]
    gain = df["sep1"] - df["sep0"]
    df["beaten_sep2"] = gain >= 2
    df["beaten_sep5"] = gain >= 5
    df["beaten_free3"] = (df["sep0"] < 3) & (df["sep1"] >= 3)
    return df
