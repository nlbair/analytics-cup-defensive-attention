import _common
from attention import config as C
from attention import viz

SOURCE = "SkillCorner open data, A-League 2024/25"
BLIND = ("90-135°", "135-180°")
done = []

p = _common.load_json("pose_checks.json")
g = p["defender_gaze"]
h = g["histogram"]
rows = [(f"{h[i]['lo']}-{h[i + 1]['hi']}°", h[i]["share"] + h[i + 1]["share"]) for i in range(0, len(h), 2)]
fig, ax = viz.bar_chart(
    [r[0] for r in rows], [r[1] for r in rows], [i == 0 for i in range(len(rows))],
    "Defenders watch the ball",
    f"Angle between a defender's head direction and the ball ({g['defender_frames']:,} defender moments)",
    "how far the head points away from the ball",
    note=f"Median {g['median_head_off_ball']:.0f}°. Head direction from SkillCorner body pose (ears to nose), 2 matches.",
    ymax=0.9)
done.append(viz.save(fig, C.FIG_DIR / "defender_gaze.png"))

rows = p["in_view_by_band"]
fig, ax = viz.bar_chart(
    [r["band"] for r in rows], [r["rate"] for r in rows], [r["band"] in BLIND for r in rows],
    "Blind-side runners are out of the marker's view",
    f"Share of runs in each band with the runner within 60° of the marker's head ({p['runs_with_marker_head']:,} runs)",
    "angle at the marker between ball and runner, at the start of the run",
    note=f"Body pose, 2 matches. The tracking angle matches the pose angle (r = {p['tracking_vs_pose_angle_corr']:.3f}), so it can stand in for pose on all 20 matches.",
    ns=[r["n"] for r in rows], ymax=1.05)
done.append(viz.save(fig, C.FIG_DIR / "pose_in_view.png"))

hl = p["head_lean"]
rows = hl["by_distance"]
fig, ax = viz.line_chart(
    [r["dist_band"] for r in rows], [r["rate"] for r in rows],
    "Defenders glance at nearby attackers, then go back to the ball",
    "Share of defender-attacker pairs where the head points closer to the attacker than the ball",
    "distance from defender to attacker", reference=0.5, reference_label="50% = no lean",
    note=f"{hl['pairs']:,} defender-attacker pairs where the attacker is 20° to 120° away from the ball line. Body pose, 2 matches.",
    ylim=(0.3, 0.6))
done.append(viz.save(fig, C.FIG_DIR / "head_lean_distance.png"))

b = _common.load_json("blind_side.json")
rows = b["beaten_by_band"]
fig, ax = viz.bar_chart(
    [r["band"] for r in rows], [r["rate"] for r in rows], [r["band"] in BLIND for r in rows],
    "Markers lose blind-side runners more often",
    f"Share of goal-side markers who lose goal side, by blind-side angle ({b['goal_side_runs']:,} runs)",
    "angle at the marker between ball and runner (over 90° = blind side)",
    note="Raw rates. Blind-side runs also start with a smaller goal-side lead, which explains most of the gap (next chart).",
    ns=[r["n"] for r in rows], ymax=0.5)
done.append(viz.save(fig, C.FIG_DIR / "blind_side_beaten.png"))

dl = b["depth_lead"]
m = [("Main model", b["main_model"], False), ("+ runner speed", b["robustness"]["plus_runner_speed"], False),
     ("Marker seen on camera", b["robustness"]["defender_seen_on_camera"], False), ("Open play only", b["robustness"]["open_play_only"], False),
     ("+ depth lead", dl["blind_plus_depth_lead"], True), ("+ depth lead (bins)", dl["blind_plus_depth_lead_bins"], True),
     ("+ log depth lead", dl["blind_plus_log_depth_lead"], True)]
fig, ax = viz.forest([k for k, _, _ in m], [v["odds_ratio"] for _, v, _ in m], [v["ci_low"] for _, v, _ in m], [v["ci_high"] for _, v, _ in m],
                     "The marker's head start explains most of the effect",
                     "Odds ratio for losing goal side, blind side vs not (95% CI). Blue = depth lead controlled",
                     note=f"Depth lead = how far the marker starts goal side of the runner, along the pitch. Other controls: separation, position, distance to last line, run type, phase. {SOURCE}.",
                     highlight=[h for _, _, h in m])
done.append(viz.save(fig, C.FIG_DIR / "blind_side_robustness.png"))

for d in done:
    print("wrote", d)
