import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import _common
from attention import config as cfg
from attention import stats

r = pd.read_parquet(cfg.WORK_DIR / "runs.parquet")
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
gs["depth_lead"] = gs["mx0"] - gs["rx0"]
gs["depth_lost"] = gs["depth_lead"] - (gs["mx1"] - gs["rx1"])
gs["angle45"] = gs["blind_angle"] / 45
gs["depth_bin"] = pd.cut(gs["depth_lead"], [0, 0.5, 1, 2, 3, 5, 8, 100]).astype(str)
bins = " + C(depth_bin)"
out["depth_lead"] = {
    "median_by_band": gs.groupby("band", observed=True)["depth_lead"].median().rename_axis("band").reset_index().astype({"band": str}).to_dict("records"),
    "blind_plus_depth_lead": stats.logit_effect(gs, "beaten", "blind_i", ctrl + " + depth_lead"),
    "blind_plus_log_depth_lead": stats.logit_effect(gs, "beaten", "blind_i", ctrl + " + np.log(depth_lead)"),
    "blind_plus_depth_lead_bins": stats.logit_effect(gs, "beaten", "blind_i", ctrl + bins),
    "angle_per_45deg_plus_depth_lead": stats.logit_effect(gs, "beaten", "angle45", ctrl + " + depth_lead"),
    "within_depth_bands": [],
}
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 100)]:
    d = gs[(gs["depth_lead"] > lo) & (gs["depth_lead"] <= hi)]
    out["depth_lead"]["within_depth_bands"].append({"band": f"{lo}-{hi} m", "blind_rate": float(d.loc[d["blind"], "beaten"].mean()), "n_blind": int(d["blind"].sum()),
                                                    "other_rate": float(d.loc[~d["blind"], "beaten"].mean()), "n_other": int((~d["blind"]).sum())})
ols = smf.ols("depth_lost ~ blind_i + depth_lead + " + ctrl, gs).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(gs["match_id"])[0]})
out["depth_lead"]["depth_lost_ols"] = {"blind_coef_m": float(ols.params["blind_i"]), "p": float(ols.pvalues["blind_i"])}
sh = gs["event_subtype"].isin(["coming_short", "dropping_off", "pulling_wide", "pulling_half_space", "support"])
out["dip_check"] = gs.assign(short_run=sh).groupby(["band", "short_run"], observed=True)["beaten"].agg(["mean", "size"]).reset_index().astype({"band": str}).rename(columns={"mean": "rate", "size": "n"}).to_dict("records")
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
out["beaten_to_dangerous_plus_depth_lead"] = stats.logit_effect(op.assign(dangerous_i=op["dangerous"].astype(int)), "dangerous_i", "beaten", ctrl.replace(" + C(team_out_of_possession_phase_type)", "") + " + np.log(depth_lead)")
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
for k, v in out["depth_lead"].items():
    if isinstance(v, dict) and "odds_ratio" in v:
        print(f"  {k}: OR {v['odds_ratio']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}] p={v['p']:.2g}")
print("  depth lost OLS", out["depth_lead"]["depth_lost_ols"])
for b in out["beaten_by_band"]:
    print(f"  {b['band']}: {b['rate']:.3f} (n={b['n']})")
