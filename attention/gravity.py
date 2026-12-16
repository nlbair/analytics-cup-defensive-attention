import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from . import config as C
from . import data
from .geometry import in_attacking_box, side_sign

FEATURES = ["x", "ay", "bx", "aby", "dist_ball", "on_ball", "pos_c", "ph_c"]
FEATURES_TEAMMATES = FEATURES + ["n_teammates10"]


def sample_frames(phases_match, step=C.GRAVITY_STEP_FRAMES):
    rows = []
    for r in phases_match.itertuples():
        for f in range(int(np.ceil(r.frame_start / step) * step), int(r.frame_end), step):
            rows.append((f, r.index, r.team_in_possession_id, side_sign(r.attacking_side), r.team_out_of_possession_phase_type))
    return pd.DataFrame(rows, columns=["frame", "phase_index", "att_team", "s", "phase_type"]).drop_duplicates("frame")


def match_samples(match_id, phases_match):
    ro = data.roster(match_id)
    sp = sample_frames(phases_match)
    t = data.load_tracking(match_id, frames=sp["frame"]).merge(sp, on="frame")
    t["bx"] = t["ball_data"].map(lambda b: b.get("x"))
    t["by"] = t["ball_data"].map(lambda b: b.get("y"))
    t["carrier"] = t["possession"].map(lambda p: p.get("player_id"))
    t = t.dropna(subset=["bx"])
    t["team_id"] = t["player_id"].map(ro.team)
    t = t[~t["player_id"].isin(ro.goalkeepers)]
    for c in ("x", "bx", "y", "by"):
        t[c] = t[c] * t["s"]
    out = []
    for f, g in t.groupby("frame"):
        at = g["att_team"].iloc[0]
        a, d = g[g["team_id"] == at], g[g["team_id"] != at]
        if a.empty or d.empty:
            continue
        ax, ay = a["x"].values, a["y"].values
        D = np.hypot(ax[:, None] - d["x"].values[None, :], ay[:, None] - d["y"].values[None, :])
        T = np.hypot(ax[:, None] - ax[None, :], ay[:, None] - ay[None, :])
        out.append(pd.DataFrame({
            "match_id": match_id, "frame": f, "phase_index": a["phase_index"].values, "phase_type": a["phase_type"].values,
            "player_id": a["player_id"].values, "team_id": a["team_id"].values, "pos": a["player_id"].map(ro.position).values,
            "x": ax, "y": ay, "bx": a["bx"].values, "by": a["by"].values,
            "dist_ball": np.hypot(ax - a["bx"].values, ay - a["by"].values),
            "on_ball": a["player_id"].values == a["carrier"].values, "detected": a["is_detected"].values,
            "def_detected_share": d["is_detected"].mean(),
            "pressure": np.where(D <= C.PRESSURE_RADIUS_M, 1 / (D + 1), 0).sum(1),
            "nearest_def": D.min(1), "interior": in_attacking_box(ax, ay, ro.pitch_length),
            "n_teammates10": (T <= 10).sum(1) - 1,
        }))
    return pd.concat(out, ignore_index=True)


def build_samples(phases=None):
    ph = phases if phases is not None else data.load_phases()
    return pd.concat([match_samples(m, g) for m, g in ph.groupby("match_id")], ignore_index=True)


def expected_pressure(df, features, n_splits=5):
    X = df.assign(ay=df["y"].abs(), aby=df["by"].abs(),
                  pos_c=df["pos"].astype("category").cat.codes, ph_c=df["phase_type"].astype("category").cat.codes)
    pred = np.zeros(len(X))
    cats = [features.index("pos_c"), features.index("ph_c")]
    for tr, te in GroupKFold(n_splits).split(X, groups=X["match_id"]):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, categorical_features=cats, random_state=0)
        m.fit(X.iloc[tr][features], X.iloc[tr]["pressure"])
        pred[te] = m.predict(X.iloc[te][features])
    r2 = 1 - ((X["pressure"] - pred) ** 2).sum() / ((X["pressure"] - X["pressure"].mean()) ** 2).sum()
    return pred, float(r2)
