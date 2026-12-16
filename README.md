# Defensive Attention: what defenders can and can't see

![Williams goal, Brisbane 0-1 Perth](figures/williams_goal.gif)

*Ball path after the shot is reconstructed as a straight line (tracking lost the ball). The goal is confirmed by match data.*

Positioning analysis usually asks where a defender stands. This project asks **where they are looking**. SkillCorner's body-pose data gives a head direction for every player, 25 times a second. We use it to measure what defenders watch, when they turn to an attacker, and which runs they cannot see. Then we test whether that blind spot costs them in 20 matches of tracking.

**Findings**
1. Defenders watch the ball: heads point a median **16°** from it.
2. They glance at attackers only when close: **53%** lean toward an attacker within 3 m, **40%** at 20 to 30 m.
3. Runs from behind the marker are almost never in view: **3 to 9%**, against 89% for runs in line with the ball.
4. Markers lose those blind-side runners more often, but **most of that gap is starting position**. With the marker's head start controlled, blind side adds about 1.15× the odds (p = 0.05 to 0.07).

## Data

- **SkillCorner body pose**: 25 fps skeletons for two A-League 2024/25 matches (Brisbane 0-1 Perth, Sydney FC 4-1 Adelaide).
- **SkillCorner open data**: 20 A-League 2024/25 matches with 10 fps broadcast tracking, Dynamic Events and season aggregates.

## Method

1. **Head direction** is the vector from the midpoint of the ears to the nose. Low-confidence skeletons are dropped (90th-percentile keypoint error over 15 cm, or a head vector under 3 cm). Pose frames are matched to tracking frames; positions agree within about 7 cm.
2. **In view** means within 60° of where the head points.
3. **Blind-side angle**: for each off-ball run, the marker is the nearest outfield defender at the run's start. The angle at the marker between the ball and the runner is 0° in line with the ball and over 90° behind the marker's back.
4. **Beaten**: among runs where the marker starts goal side (6,329), the marker is beaten if they are no longer goal side when the run ends.
5. **Models**: logistic regressions with controls for separation, pitch position, distance to the last defensive line, run type and defensive phase. A final control is the **depth lead**, which is how far the marker starts goal side of the runner, along the pitch.

## Results

### 1. Defenders watch the ball

![Defender gaze](figures/defender_gaze.png)

76% of defender heads point within 30° of the ball, and only 2% more than 90° away.

### 2. Blind-side runners are out of sight

![Runner in view by angle](figures/pose_in_view.png)

The tracking blind-side angle agrees with the pose angle almost perfectly (r = 0.983), so it can measure sight on all 20 matches.

### 3. Defenders glance at nearby attackers

![Head lean](figures/head_lean_distance.png)

The lean toward attackers falls steadily with distance. It is stronger inside the box (51% vs 42%) and when the attacker has the ball (55%).

### 4. Does the blind spot cost them?

![Beaten rate by blind-side angle](figures/blind_side_beaten.png)

Raw rates say yes. With the usual controls, blind side gives 1.62× the odds, and that holds with runner speed, camera-detected markers only, and open play only.

![Robustness](figures/blind_side_robustness.png)

But blind-side runners also start **closer to level**. At the same distance, a runner behind the marker's back tends to be off to the side, so the marker's depth lead is smaller (median 2.0 m at 135 to 180° vs 3.5 m at 45 to 90°), and a small lead is easier to lose. With the depth lead controlled:

- Blind side adds about **1.15×** the odds (95% CI 0.99 to 1.34). Specifications range from 1.15 to 1.26.
- The smooth "more angle, more beaten" trend disappears (1.02 per 45°, p = 0.65).
- Within every depth band, blind-side runs are still beaten 5 to 9 points more often.
- Metres of depth lost show no blind-side difference.

Where the marker stands explains most of why blind-side runs work. Losing sight adds a small extra effect.

### 5. Why beating the marker matters

A beaten marker makes the run more likely to be **dangerous** (odds ratio 1.93 with the depth lead controlled) and somewhat more likely to end in a **shot** (1.20, p = 0.07). Passers don't find these runs more often, because the pass is harder: expected completion is 0.67 vs 0.79. The runner wins the position, but the pass that would use it is harder to play.

### What did not work

- **Player rankings.** Per-player "gravity" falls to 0.3 to 0.5 reliability when split by match. Pose "attention" (0.74, split by time) is no steadier than a simple proximity score (0.71). We report situations, not leaderboards.
- **Head checks.** Markers whose head was on the runner were *more* often beaten (odds ratio 2.04, 514 runs): defenders look at runners who are already escaping.
- **The 45 to 90° dip** in beaten rate is unexplained. It is not short runs toward the ball, which are rarely beaten (about 10%).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py
```

This downloads the data (about 1.3 GB of pose zips) and writes every number to `results/*.json`, plus the figures and the clip. Set `ATTENTION_DATA_DIR` and `ATTENTION_POSE_DIR` to reuse data you already have. Tests: `python -m unittest discover -s tests -t .`.

The `attention` package is reusable: pose head and shoulder direction matched to tracking, blind-side geometry and run building.

## Limitations

- Pose covers two matches. The tracking angle extends the sight measure to 20, but gaze and head lean rest on two.
- Only 66% of tracked positions are detected by the broadcast camera. The rest are extrapolated.
- 20 matches from one league. Each team appears in only 1 to 7 of them.

## Credits

Data: [SkillCorner open data](https://github.com/SkillCorner/opendata) and SkillCorner body-pose samples. Built for the PySport Analytics Cup 2.0. Code under the MIT License.
