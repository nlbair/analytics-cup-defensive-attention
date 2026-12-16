import pandas as pd
import _common
from attention import config as C
from attention import data, stats

s = pd.read_parquet(C.WORK_DIR / "gravity_samples.parquet")
subsets = {"all": s, "off_ball": s[~s["on_ball"]], "open_play": s[s["phase_type"] != "defending_set_play"],
           "attacker_and_defenders_seen": s[s["detected"] & (s["def_detected_share"] >= 0.8)], "forwards_and_wide_attackers": s[s["pos"].isin(["Center Forward", "Wide Attacker"])]}
out = {"stability_by_match": {}}
for col in ("pressure", "gravity_context", "gravity_teammates"):
    out["stability_by_match"][col] = {k: stats.split_half_by_match(v, "player_id", col, 100) for k, v in subsets.items()}
pl = s.groupby(["player_id", "pos"]).agg(g=("gravity_context", "mean"), gB=("gravity_teammates", "mean"), n=("pressure", "size")).reset_index()
pl = pl[pl["n"] >= 300]
agg = data.load_aggregates("obr")[["player_id", "performance_count", "offballrun_count_p30tip", "offballrun_count_targeted_p30tip", "offballrun_count_received_p30tip", "offballrun_count_shotwithin10s_p30tip", "behindrun_count_p30tip"]].merge(
    data.load_aggregates("passing")[["player_id", "pass_count_dangerous_attempted_p30tip", "pass_count_linebreak_completed_p30tip"]], on="player_id", how="outer")
m = pl.merge(agg, on="player_id")
m = m[m["performance_count"] >= 5]
season = {}
for c in [c for c in agg.columns if c.endswith("p30tip")]:
    cw = m[c] - m.groupby("pos")[c].transform("mean")
    season[c] = {g: stats.spearman(m[g] - m.groupby("pos")[g].transform("mean"), cw) for g in ("g", "gB")}
out["season_within_position"] = season
out["season_players"] = len(m)
_common.save_json(out, "gravity.json")
for col, d in out["stability_by_match"].items():
    print(col, {k: round(v["spearman_brown"], 2) for k, v in d.items()})
print("season players", len(m), {k: round(v["gB"]["rho"], 2) for k, v in season.items()})
