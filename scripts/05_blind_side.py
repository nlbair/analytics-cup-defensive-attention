import numpy as np
import pandas as pd
import _common
from attention import config as C
from attention import stats

r = pd.read_parquet(C.WORK_DIR / "runs.parquet")
r["ay"] = r["y_start"].abs()
out = {"n_runs": len(r), "blind_share": float(r["blind"].mean())}
defs = {}
for c in ("beaten_goal_side", "beaten_sep2", "beaten_sep5", "beaten_free3"):
    defs[c] = {"rate": float(r[c].mean())}
    for y in ("dangerous", "targeted", "lead_to_shot"):
        defs[c][y] = {"if_beaten": float(r.loc[r[c], y].mean()), "if_not": float(r.loc[~r[c], y].mean())}
out["beaten_definitions"] = defs
gs = r[r["marker_goal_side0"]].dropna(subset=["delta_to_last_defensive_line_start", "speed_avg"]).copy()
gs["blind_i"] = gs["blind"].astype(int)
gs["beaten"] = gs["beaten_goal_side"].astype(int)
ctrl = "sep0 + x_start + I(x_start**2) + ay + delta_to_last_defensive_line_start + C(event_subtype) + C(team_out_of_possession_phase_type)"
gs["band"] = pd.cut(gs["blind_angle"], [0, 45, 90, 135, 180], labels=["0-45°", "45-90°", "90-135°", "135-180°"])
out["goal_side_runs"] = len(gs)
out["beaten_rate"] = float(gs["beaten"].mean())
out["beaten_by_band"] = stats.rate_table(gs, "band", "beaten")
out["main_model"] = stats.logit_effect(gs, "beaten", "blind_i", ctrl)
out["robustness"] = {
    "plus_runner_speed": stats.logit_effect(gs, "beaten", "blind_i", ctrl + " + speed_avg"),
    "defender_seen_on_camera": stats.logit_effect(gs[gs["marker_detected"]], "beaten", "blind_i", ctrl),
    "open_play_only": stats.logit_effect(gs[gs["team_out_of_possession_phase_type"] != "defending_set_play"], "beaten", "blind_i", ctrl),
    "continuous_angle_per_45deg": stats.logit_effect(gs.assign(angle45=gs["blind_angle"] / 45), "beaten", "angle45", ctrl),
}
op = gs[gs["team_out_of_possession_phase_type"] != "defending_set_play"].copy()
chain = {}
for y in ("dangerous", "targeted", "received", "lead_to_shot"):
    oy = op
    for c in ("event_subtype", "team_out_of_possession_phase_type"):
        m = oy.groupby(c)[y].transform("mean")
        oy = oy[(m > 0) & (m < 1)]
    chain[y] = {"beaten_effect": stats.logit_effect(oy, y, "beaten", ctrl), "blind_effect": stats.logit_effect(oy, y, "blind_i", ctrl),
                "rate_if_beaten": float(op.loc[op["beaten"] == 1, y].mean()), "rate_if_not": float(op.loc[op["beaten"] == 0, y].mean())}
out["chain_open_play"] = chain
op["grp"] = np.select([op["blind"] & op["beaten_goal_side"], op["beaten_goal_side"]], ["blind_and_beaten", "beaten_not_blind"], "not_beaten")
out["passer"] = {"by_group": op.groupby("grp").agg(n=("event_id", "size"), xpass_completion=("xpass_completion", "mean"), dangerous=("dangerous", "mean"), targeted=("targeted", "mean")).reset_index().to_dict("records")}
op["bb"] = (op["blind"] & op["beaten_goal_side"]).astype(int)
out["passer"]["targeted_given_difficulty"] = stats.logit_effect(op.dropna(subset=["xpass_completion", "xthreat"]), "targeted", "bb", "xpass_completion + xthreat + C(event_subtype) + x_start")
hi = op[(op["xpass_completion"] >= 0.6) & (op["dangerous"] == True)]
out["passer"]["dangerous_and_completable_targeted_rate"] = float(hi["targeted"].mean())
_common.save_json(out, "blind_side.json")
m = out["main_model"]
print(f"goal-side runs {len(gs)}, beaten {out['beaten_rate']:.3f}; blind OR {m['odds_ratio']:.2f} [{m['ci_low']:.2f}, {m['ci_high']:.2f}] p={m['p']:.2g} LR={m['lr']:.1f}")
for k, v in out["robustness"].items():
    print(f"  {k}: OR {v['odds_ratio']:.2f} p={v['p']:.2g}")
for b in out["beaten_by_band"]:
    print(f"  {b['band']}: {b['rate']:.3f} (n={b['n']})")
