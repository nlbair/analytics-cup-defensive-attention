import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import _common
from attention import config as cfg
from attention import data, stats

r = pd.read_parquet(cfg.WORK_DIR / "runs.parquet")
h = pd.read_parquet(cfg.WORK_DIR / "run_heads.parquet")
h0 = h[h["offset"] == 0].merge(r, on=["match_id", "event_id"])
h0["in_view"] = h0["head_off_runner"] <= cfg.VIEW_HALF_ANGLE_DEG
h0["band"] = pd.cut(h0["blind_angle"], [0, 45, 90, 135, 180], labels=["0-45°", "45-90°", "90-135°", "135-180°"])
out = {"runs_with_marker_head": len(h0),
       "tracking_vs_pose_angle_corr": float(np.corrcoef(h0["blind_angle"], h0["runner_off_ball"])[0, 1]),
       "in_view_by_band": stats.rate_table(h0, "band", "in_view")}
gs = h0[h0["marker_goal_side0"]].copy()
gs["beaten"] = gs["beaten_goal_side"].astype(int)
gs["in_view_i"] = gs["in_view"].astype(int)
out["head_check"] = {"n": len(gs), "beaten_if_in_view": float(gs.loc[gs["in_view"], "beaten"].mean()), "beaten_if_not": float(gs.loc[~gs["in_view"], "beaten"].mean()),
                     "model": stats.logit_effect(gs, "beaten", "in_view_i", "blind_angle + sep0 + x_start + C(event_subtype)")}
o = pd.read_parquet(cfg.WORK_DIR / "pose_orientations.parquet")
s = pd.read_parquet(cfg.WORK_DIR / "gravity_samples.parquet")
out["head_coverage"] = float(o["head_deg"].notna().mean())
lp = pd.read_parquet(cfg.WORK_DIR / "lean_pairs.parquet").drop_duplicates(["match_id", "frame", "defender_id"]).dropna(subset=["head_off_ball"])
edges = list(range(0, 181, 15))
hist = pd.cut(lp["head_off_ball"], edges, include_lowest=True).value_counts(normalize=True, sort=False)
out["defender_gaze"] = {"defender_frames": len(lp), "median_head_off_ball": float(lp["head_off_ball"].median()),
                        "share_within_30": float((lp["head_off_ball"] <= 30).mean()), "share_within_60": float((lp["head_off_ball"] <= 60).mean()),
                        "share_beyond_90": float((lp["head_off_ball"] > 90).mean()),
                        "histogram": [{"lo": int(a.left if a.left > 0 else 0), "hi": int(a.right), "share": float(v)} for a, v in hist.items()]}
pr = pd.read_parquet(cfg.WORK_DIR / "lean_pairs.parquet").merge(
    s[["match_id", "frame", "player_id", "pos", "x", "y", "dist_ball", "on_ball", "interior", "gravity_teammates", "phase_type"]], on=["match_id", "frame", "player_id"])
d = pr[pr["att_off_ball"].between(20, 120) & (pr["head_off_ball"] > 10)].copy()
d["toward"] = (d["head_off_att"] < d["att_off_ball"]).astype(int)
d["dist_band"] = pd.cut(d["dist"], [0, 3, 6, 10, 15, 20, 30], labels=["0-3 m", "3-6 m", "6-10 m", "10-15 m", "15-20 m", "20-30 m"])
out["head_lean"] = {"pairs": len(d), "overall": float(d["toward"].mean()), "by_distance": stats.rate_table(d, "dist_band", "toward"),
                    "in_box": float(d.loc[d["interior"], "toward"].mean()), "outside_box": float(d.loc[~d["interior"], "toward"].mean()),
                    "on_ball": float(d.loc[d["on_ball"], "toward"].mean()), "off_ball": float(d.loc[~d["on_ball"], "toward"].mean())}
m = smf.logit("toward ~ np.log(dist) + att_off_ball + x + np.abs(y) + dist_ball + C(pos)", d).fit(disp=0)
out["head_lean"]["log_dist_coef"] = float(m.params["np.log(dist)"])
out["head_lean"]["log_dist_p"] = float(m.pvalues["np.log(dist)"])
d["attention"] = d["toward"] - m.predict(d)
out["attention_player"] = {"stability_half_vs_half": stats.split_half_by_time(d, "player_id", "attention", 150),
                           "proximity_gravity_same_matches_half_vs_half": stats.split_half_by_time(s[s["match_id"].isin(list(cfg.POSE_FILES))], "player_id", "gravity_teammates", 150)}
pl = d.groupby("player_id").agg(attention=("attention", "mean"), n=("attention", "size"), prox=("gravity_teammates", "mean")).reset_index()
pl = pl[pl["n"] >= 300]
out["attention_player"]["vs_proximity_gravity"] = stats.spearman(pl["attention"], pl["prox"])
obr = data.load_aggregates("obr")
mm = pl.merge(obr, on="player_id")
mm = mm[mm["performance_count"] >= 5]
out["attention_player"]["season"] = {c: stats.spearman(mm["attention"], mm[c]) for c in ("behindrun_count_p30tip", "offballrun_count_targeted_p30tip", "offballrun_count_received_p30tip", "offballrun_count_shotwithin10s_p30tip")}
_common.save_json(out, "pose_checks.json")
print("defender gaze", {k: round(v, 3) for k, v in out["defender_gaze"].items() if k != "histogram"})
print("runs with marker head", len(h0), "| angle corr", round(out["tracking_vs_pose_angle_corr"], 3))
for b in out["in_view_by_band"]:
    print(f"  in view {b['band']}: {b['rate']:.3f} (n={b['n']})")
print("head lean overall", round(out["head_lean"]["overall"], 3), [(b["dist_band"], round(b["rate"], 3)) for b in out["head_lean"]["by_distance"]])
print("attention stability", out["attention_player"]["stability_half_vs_half"], "season", {k: round(v["rho"], 2) for k, v in out["attention_player"]["season"].items()})
