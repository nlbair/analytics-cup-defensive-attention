import _common
from attention import config as C
from attention import viz

SOURCE = "SkillCorner open data, A-League 2024/25"
done = []

if (C.RESULTS_DIR / "blind_side.json").exists():
    b = _common.load_json("blind_side.json")
    rows = b["beaten_by_band"]
    fig, ax = viz.bar_chart(
        [r["band"] for r in rows], [r["rate"] for r in rows], [r["band"] in ("90-135°", "135-180°") for r in rows],
        "Runs on a defender's blind side lose the marker more often",
        f"Share of runs where the goal-side marker loses goal side, by blind-side angle ({b['goal_side_runs']:,} runs)",
        "angle at the marker between ball and runner (over 90° = blind side)",
        note=f"Blind side vs not, with controls: odds ratio {b['main_model']['odds_ratio']:.2f} (95% CI {b['main_model']['ci_low']:.2f} to {b['main_model']['ci_high']:.2f}). {SOURCE}, 20 matches.",
        ns=[r["n"] for r in rows], ymax=0.5)
    done.append(viz.save(fig, C.FIG_DIR / "blind_side_beaten.png"))
    labels = {"main_model": "Main model", "plus_runner_speed": "+ runner speed", "defender_seen_on_camera": "Marker seen on camera",
              "open_play_only": "Open play only"}
    m = [("Main model", b["main_model"])] + [(labels[k], v) for k, v in b["robustness"].items() if k in labels]
    fig, ax = viz.forest([k for k, _ in m], [v["odds_ratio"] for _, v in m], [v["ci_low"] for _, v in m], [v["ci_high"] for _, v in m],
                         "The blind-side effect survives every check",
                         "Odds ratio for the marker losing goal side, blind side vs not, with 95% CI",
                         note=f"Controls: separation, pitch position, distance to last line, run type, defensive phase. {SOURCE}.")
    done.append(viz.save(fig, C.FIG_DIR / "blind_side_robustness.png"))

if (C.RESULTS_DIR / "pose_checks.json").exists():
    p = _common.load_json("pose_checks.json")
    rows = p["in_view_by_band"]
    fig, ax = viz.bar_chart(
        [r["band"] for r in rows], [r["rate"] for r in rows], [r["band"] in ("90-135°", "135-180°") for r in rows],
        "Body pose confirms it: blind-side runners are out of sight",
        f"Share of runs where the runner is within 60° of where the marker's head points ({p['runs_with_marker_head']:,} runs)",
        "tracking blind-side angle at the start of the run",
        note=f"Head direction from SkillCorner body pose (ears to nose), 2 matches. Tracking angle vs pose angle: r = {p['tracking_vs_pose_angle_corr']:.3f}.",
        ns=[r["n"] for r in rows], ymax=1.05)
    done.append(viz.save(fig, C.FIG_DIR / "pose_in_view.png"))
    hl = p["head_lean"]
    rows = hl["by_distance"]
    fig, ax = viz.line_chart(
        [r["dist_band"] for r in rows], [r["rate"] for r in rows],
        "Defenders watch nearby attackers, then go back to the ball",
        "Share of defender-attacker pairs where the head points closer to the attacker than the ball",
        "distance from defender to attacker", reference=0.5, reference_label="50% = no lean",
        note=f"{hl['pairs']:,} defender-attacker pairs where the attacker is 20° to 120° away from the ball line. Body pose, 2 matches.",
        ylim=(0.3, 0.6))
    done.append(viz.save(fig, C.FIG_DIR / "head_lean_distance.png"))

for d in done:
    print("wrote", d)
