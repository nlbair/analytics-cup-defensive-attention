import math

import numpy as np
import pandas as pd

from . import config as C
from . import data
from .geometry import tracking_to_pose_frame, wrap_deg


def _err(j, name):
    v = j[name].get("p90_mae_cm")
    return v if v is not None else math.inf


def head_heading(joints, max_err_cm=C.HEAD_MAX_ERR_CM):
    if not joints or not all(joints.get(k) for k in ("nose", "lEar", "rEar")):
        return None
    if max(_err(joints, "nose"), _err(joints, "lEar"), _err(joints, "rEar")) > max_err_cm:
        return None
    mx = (joints["lEar"]["xyz"][0] + joints["rEar"]["xyz"][0]) / 2
    my = (joints["lEar"]["xyz"][1] + joints["rEar"]["xyz"][1]) / 2
    hx, hy = joints["nose"]["xyz"][0] - mx, joints["nose"]["xyz"][1] - my
    if math.hypot(hx, hy) < C.HEAD_MIN_LEN_M:
        return None
    return math.degrees(math.atan2(hy, hx))


def shoulder_heading(joints, max_err_cm=C.HEAD_MAX_ERR_CM):
    if not joints or not joints.get("lShoulder") or not joints.get("rShoulder"):
        return None
    lx, ly, _ = joints["lShoulder"]["xyz"]
    rx, ry, _ = joints["rShoulder"]["xyz"]
    width = math.hypot(rx - lx, ry - ly)
    if not C.SHOULDER_WIDTH_M[0] <= width <= C.SHOULDER_WIDTH_M[1]:
        return None
    if max(_err(joints, "lShoulder"), _err(joints, "rShoulder")) > max_err_cm:
        return None
    return math.degrees(math.atan2(rx - lx, -(ry - ly)))


def orientations(match_id, tracking_frames):
    lookup = {}
    for f in tracking_frames:
        lookup.setdefault(tracking_to_pose_frame(f), f)
    rows = []
    for pf, rec in data.iter_pose_frames(match_id, lookup):
        tf = lookup[pf]
        for p in rec["player_data"]:
            j = p.get("joints")
            rows.append((tf, p["player_id"], head_heading(j), shoulder_heading(j)))
    df = pd.DataFrame(rows, columns=["frame", "player_id", "head_deg", "shoulder_deg"])
    df["match_id"] = match_id
    return df


def in_view(head_deg, target_deg, half_angle=C.VIEW_HALF_ANGLE_DEG):
    return np.abs(wrap_deg(np.asarray(head_deg) - np.asarray(target_deg))) <= half_angle


def leans_toward(head_off_attacker, attacker_off_ball):
    return np.asarray(head_off_attacker) < np.asarray(attacker_off_ball)


def lean_pairs(match_id, samples, orient):
    ro = data.roster(match_id)
    frames = sorted(samples["frame"].unique())
    t = data.load_tracking(match_id, frames=frames, columns=["frame", "player_id", "x", "y", "is_detected", "ball_data"])
    ball = t.drop_duplicates("frame").set_index("frame")["ball_data"]
    t = t.merge(orient[["frame", "player_id", "head_deg"]], on=["frame", "player_id"], how="left")
    t["team_id"] = t["player_id"].map(ro.team)
    att_by_frame = samples.drop_duplicates("frame").set_index("frame")["team_id"]
    rows = []
    for f, fr in t.groupby("frame"):
        b = data.ball_xy(ball.get(f))
        if f not in att_by_frame.index or b is None:
            continue
        at = att_by_frame[f]
        A = fr[(fr["team_id"] == at) & (~fr["player_id"].isin(ro.goalkeepers))]
        D = fr[(fr["team_id"] != at) & (~fr["player_id"].isin(ro.goalkeepers)) & fr["head_deg"].notna()]
        if A.empty or D.empty:
            continue
        dx = A["x"].values[None, :] - D["x"].values[:, None]
        dy = A["y"].values[None, :] - D["y"].values[:, None]
        dist = np.hypot(dx, dy)
        dir_att = np.degrees(np.arctan2(dy, dx))
        dir_ball = np.degrees(np.arctan2(b[1] - D["y"].values, b[0] - D["x"].values))[:, None]
        head = D["head_deg"].values[:, None]
        att_off_ball = np.abs(wrap_deg(dir_att - dir_ball))
        head_off_att = np.abs(wrap_deg(head - dir_att))
        head_off_ball = np.broadcast_to(np.abs(wrap_deg(head - dir_ball)), dist.shape)
        ii, kk = np.nonzero(dist <= C.LEAN_MAX_DIST_M)
        for i, k in zip(ii, kk):
            rows.append((match_id, f, int(D["player_id"].iloc[i]), int(A["player_id"].iloc[k]), dist[i, k],
                         att_off_ball[i, k], head_off_att[i, k], head_off_ball[i, k], bool(D["is_detected"].iloc[i])))
    return pd.DataFrame(rows, columns=["match_id", "frame", "defender_id", "player_id", "dist", "att_off_ball", "head_off_att", "head_off_ball", "def_detected"])


def marker_heads_at(match_id, runs, offsets=(0, -5)):
    ro_frames = {}
    for r in runs.itertuples():
        for off in offsets:
            ro_frames.setdefault(tracking_to_pose_frame(r.frame_start + off), []).append((r, off))
    rows = []
    for pf, rec in data.iter_pose_frames(match_id, ro_frames):
        players = {p["player_id"]: p for p in rec["player_data"]}
        b = rec.get("ball_data") or {}
        for r, off in ro_frames[pf]:
            mk, rn = players.get(r.marker_id), players.get(r.runner_id)
            if not mk or not rn or b.get("x") is None:
                continue
            head = head_heading(mk.get("joints"))
            if head is None:
                continue
            d_ball = math.degrees(math.atan2(b["y"] - mk["y"], b["x"] - mk["x"]))
            d_run = math.degrees(math.atan2(rn["y"] - mk["y"], rn["x"] - mk["x"]))
            rows.append(dict(match_id=match_id, event_id=r.event_id, offset=off,
                             head_off_runner=abs(wrap_deg(head - d_run)), head_off_ball=abs(wrap_deg(head - d_ball)),
                             runner_off_ball=abs(wrap_deg(d_run - d_ball))))
    return pd.DataFrame(rows)
