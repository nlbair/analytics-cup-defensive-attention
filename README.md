# Defensive Attention: blind-side runs beat markers

![Williams goal, Brisbane 0-1 Perth](figures/williams_goal.gif)

*Ball path after the shot is reconstructed as a straight line (tracking lost the ball). The goal is confirmed by match data.*

A defender can only guard what they can see. This project measures where a marker can see, using broadcast tracking from 20 A-League matches and body-pose data from two of them. It tests one question: **when a runner goes behind the marker's back, does the marker lose them?**

The answer is yes. Goal-side markers lose goal side on **42%** of runs from directly behind them, against **19 to 27%** for runs they can see. Body pose confirms the angle is about sight: blind-side runners are in the marker's view only **3 to 9%** of the time.

## Data

- **SkillCorner open data**: 20 A-League 2024/25 matches with 10 fps broadcast tracking, Dynamic Events and season aggregates.
- **SkillCorner body pose**: 25 fps skeletons for two matches (Brisbane 0-1 Perth, Sydney FC 4-1 Adelaide). These give head and shoulder direction for every player.

## Method

1. **Runs and markers.** For each off-ball run in Dynamic Events, the marker is the nearest outfield defender at the run's start.
2. **Blind-side angle.** At the marker, we take the angle between the ball and the runner. At 0° the runner is in line with the ball. Over 90° the runner is behind the marker's back while the marker watches the ball.
3. **Beaten.** We keep runs where the marker starts goal side of the runner (6,329 runs). A marker is beaten if they are no longer goal side when the run ends. Of four definitions we tested, this is the only one linked to more dangerous runs.
4. **Model.** A logistic regression of beaten on blind side (angle over 90°). It controls for starting separation, pitch position (x, x², |y|), distance to the last defensive line, run type, and the defending team's phase.
5. **Pose check.** Head direction is the vector from the midpoint of the ears to the nose. Low-confidence skeletons are dropped (90th-percentile keypoint error over 15 cm, or a head vector under 3 cm). The runner counts as "in view" when they are within 60° of where the marker's head points.

## Results

### 1. Blind-side runs beat the marker

![Beaten rate by blind-side angle](figures/blind_side_beaten.png)

Blind side raises the odds of the marker losing goal side by **1.62×** (95% CI 1.40 to 1.87, p = 5e-11). Each extra 45° of angle adds 1.19×. One oddity: runs at 45 to 90° are beaten less often than runs at 0 to 45°. Runs in line with the ball are often short runs toward it, where goal side flips easily.

![Robustness](figures/blind_side_robustness.png)

The odds ratio stays at 1.59 to 1.62 when we add runner speed, keep only runs where the marker was seen by the camera (not extrapolated), or drop set pieces.

### 2. Pose confirms it is about sight

![Runner in view by angle](figures/pose_in_view.png)

On the two pose matches, the tracking angle and the pose angle agree almost perfectly (r = 0.983). So the tracking measure can stand in for pose on all 20 matches. Runs at 0 to 45° are in the marker's view 89% of the time; runs at 135 to 180° only 3%.

Pose also shows where defenders look. Off the ball, heads track the ball (median 15° off), while shoulders follow the running direction.

![Head lean](figures/head_lean_distance.png)

Defenders turn their heads toward nearby attackers: within 3 m, 53% of heads lean toward the attacker rather than the ball. The share falls steadily with distance, to 40% at 20 to 30 m.

### 3. What happens after the marker is beaten

In open play, a beaten marker makes the run more likely to be **dangerous** (odds ratio 1.76) and somewhat more likely to lead to a **shot** within the possession (1.20, p = 0.07). But beaten runs are **not targeted more often** by the passer (1.10, p = 0.19). The pass to a blind-side runner who has beaten the marker is harder: expected completion is 0.67, against 0.79 for runs where the marker holds. Holding pass difficulty fixed, passers find these runs at the normal rate. The runner wins the position, but the pass that would use it is harder to play.

### What did not work

- **Player rankings.** Per-player "gravity" (pressure drawn beyond what position predicts) falls to 0.3 to 0.5 reliability when split by match. Per-player pose "attention" (0.74 split by time) is no steadier than a simple proximity-based gravity score (0.71). We report situations, not leaderboards.
- **Head checks.** Holding the angle fixed, markers whose head was on the runner were *more* often beaten (odds ratio 2.04, 514 runs). Defenders look at runners who are already getting away, so this is reverse causation and we do not claim it.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

`run_all.py` downloads the open data (about 1.3 GB of pose zips), builds the tables in `work/`, writes numbers to `results/*.json`, figures to `figures/`, and the clip. To reuse data you already have, set `ATTENTION_DATA_DIR` and `ATTENTION_POSE_DIR`. Tests: `python -m unittest discover -s tests -t .`.

The `attention` package holds the reusable parts: blind-side geometry, run building, pose orientation matched to tracking frames, and plotting.

## Limitations

- 20 matches from one league, and each team appears in only 1 to 7 of them.
- Broadcast tracking: only 66% of player positions are detected by the camera. The rest are extrapolated. The camera-detected check above guards against this.
- Pose is from two matches only. It validates the angle but cannot carry the main result alone.
- "Beaten" is a positional outcome, not a goal. The link to shots is suggestive (p = 0.07), not proven.

## Credits

Data: [SkillCorner open data](https://github.com/SkillCorner/opendata) and SkillCorner body-pose samples. Built for the PySport Analytics Cup 2.0. Code under the MIT License.
