# One-minute pitch: script draft

About 150 spoken words. Times are targets.

| Time | On screen | Voice-over |
|---|---|---|
| 0:00 to 0:08 | Title card: "Defensive Attention" | A defender can only guard what they can see. So what happens when a run starts behind their back? |
| 0:08 to 0:22 | Williams goal clip (`figures/williams_goal.gif`), paused on the "start" freeze, then played | Perth's only goal against Brisbane. Walid Shour is goal side of Williams, but his head, from SkillCorner's pose data, points at the ball. Williams runs behind him. Shour turns only as the ball arrives. Too late. |
| 0:22 to 0:36 | `figures/blind_side_beaten.png`, bars build left to right | Across 6,329 runs in 20 A-League matches, markers lose goal side on 19 to 27 percent of runs they can see, and 42 percent of runs from directly behind. That's 1.6 times the odds, with controls. |
| 0:36 to 0:46 | `figures/pose_in_view.png` | Body pose shows the angle is really about sight. Blind-side runners are in the marker's view only 3 to 9 percent of the time. |
| 0:46 to 0:55 | `figures/blind_side_robustness.png` | It holds for runner speed, for camera-detected defenders only, and in open play. Beaten markers lead to more dangerous runs. |
| 0:55 to 1:00 | Repo URL and "Code: MIT" | Every number rebuilds from one script. The code is on GitHub. |

Notes

- Say "with controls" once, don't explain it. The README covers it.
- The clip already carries the note that the ball path after the shot is reconstructed. Keep it visible when the clip plays.
- If time is short, drop the robustness line (0:46 to 0:55) first.
