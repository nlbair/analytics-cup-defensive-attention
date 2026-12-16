import math
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import config as C
from . import data
from .geometry import side_sign, tracking_to_pose_frame
from .pose import head_heading


def _player_heads(match_id, player_id, frames):
    lookup = {tracking_to_pose_frame(f): f for f in frames}
    out = {}
    for pf, rec in data.iter_pose_frames(match_id, lookup):
        for p in rec["player_data"]:
            if p["player_id"] == player_id:
                h = head_heading(p.get("joints"))
                if h is not None:
                    out[lookup[pf]] = h
    return out


def _pitch(ax, L, W, goal_x, s):
    ax.set_facecolor("#dfeedd")
    for depth, width in ((16.5, 40.32), (5.5, 18.32)):
        x0 = goal_x - depth if s > 0 else goal_x
        ax.add_patch(patches.Rectangle((x0, -width / 2), depth, width, fill=False, color="white", lw=2))
    ax.plot([goal_x, goal_x], [-W / 2, W / 2], color="white", lw=2)
    ax.plot([0, 0], [-W / 2, W / 2], color="white", lw=2)
    ax.add_patch(patches.Rectangle((goal_x if s > 0 else goal_x - 2, -3.66), 2, 7.32, facecolor="white", edgecolor="black", lw=2, hatch="///", alpha=0.9, zorder=2))


def _name(ax, x, y, gap, right, text, color):
    if x > right:
        return
    if x + gap + 0.75 * len(text) > right:
        ax.text(x + 1.0, y - 3.4, text, ha="right", fontsize=13, weight="bold", color=color, zorder=8, clip_on=True)
    else:
        ax.text(x + gap, y, text, ha="left", fontsize=13, weight="bold", color=color, zorder=8, clip_on=True)


def render_goal_clip(match_id, run, shot_frame, out_path, view, title, goal_label, target_y=-2.0,
                     reconstruct_frames=5, lead_frames=30, start_hold=20, shot_hold=8, end_hold=25):
    ro = data.roster(match_id)
    runner, marker = int(run["runner_id"]), int(run["marker_id"])
    fs = int(run["frame_start"])
    s = side_sign(run["attacking_side"])
    goal_x = s * ro.pitch_length / 2
    a0, a1 = fs - lead_frames, shot_frame + reconstruct_frames
    t = data.load_tracking(match_id, frames=range(a0, a1 + 1))
    t = t.assign(team_id=t["player_id"].map(ro.team))
    att = ro.team[runner]
    frames = sorted(t["frame"].unique())
    G = {f: g.set_index("player_id") for f, g in t.groupby("frame")}
    ball = {f: data.ball_xy(g["ball_data"].iloc[0]) for f, g in t.groupby("frame")}
    b0 = ball[shot_frame]
    target = (goal_x + s * 0.8, target_y)
    for k in range(1, reconstruct_frames + 1):
        ball[shot_frame + k] = (b0[0] + (target[0] - b0[0]) * k / reconstruct_frames, b0[1] + (target[1] - b0[1]) * k / reconstruct_frames)
    heads = _player_heads(match_id, marker, frames)
    seq = ([(f, None) for f in frames if f < fs] + [(fs, "start")] * start_hold + [(f, None) for f in frames if fs <= f < shot_frame]
           + [(shot_frame, "shot")] * shot_hold + [(f, "recon") for f in frames if shot_frame < f <= a1] + [(a1, "goal")] * end_hold)
    cx, cy, half = view
    fig, ax = plt.subplots(figsize=(10, 7.6))
    fig.subplots_adjust(bottom=0.12, top=0.94)
    state = {"head": None, "f": -99}

    def draw(i):
        f, tag = seq[i]
        g = G[f]
        ax.clear()
        _pitch(ax, ro.pitch_length, ro.pitch_width, goal_x, s)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half / 1.43, cy + half / 1.43)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        others = g.drop([p for p in (runner, marker) if p in g.index])
        ax.scatter(others["x"], others["y"], c=np.where(others["team_id"] == att, "#9db8d6", "#e0a9a9"), s=60, alpha=0.55, zorder=3, edgecolors="none")
        if f in heads:
            state["head"], state["f"] = heads[f], f
        hd = state["head"] if f - state["f"] <= 10 else None
        mx, my = g.at[marker, "x"], g.at[marker, "y"]
        if hd is not None:
            ax.add_patch(patches.Wedge((mx, my), 30, hd - C.VIEW_HALF_ANGLE_DEG, hd + C.VIEW_HALF_ANGLE_DEG, color="orange", alpha=0.3, zorder=1))
            ax.annotate("", xy=(mx + 4 * math.cos(math.radians(hd)), my + 4 * math.sin(math.radians(hd))), xytext=(mx, my),
                        arrowprops=dict(arrowstyle="-|>", color="darkred", lw=2.5), zorder=6)
        tr = t[(t["player_id"] == runner) & (t["frame"] >= fs) & (t["frame"] <= f)]
        if len(tr) > 1:
            ax.plot(tr["x"], tr["y"], color="goldenrod", lw=3, ls="--", zorder=4)
        trail = [ball[q] for q in frames if f - 12 <= q <= f and ball.get(q) is not None]
        if len(trail) > 1:
            ax.plot([b[0] for b in trail], [b[1] for b in trail], color="black", lw=1.2, alpha=0.6, zorder=4)
        rx, ry = g.at[runner, "x"], g.at[runner, "y"]
        ax.scatter([mx], [my], c="crimson", s=380, edgecolors="black", linewidths=2.5, zorder=7)
        _name(ax, mx, my + 1.4, 1.5, cx + half, ro.name[marker], "crimson")
        ax.scatter([rx], [ry], c="gold", s=420, edgecolors="black", linewidths=2.5, zorder=7)
        _name(ax, rx, ry + 0.8, 1.6, cx + half, ro.name[runner], "black")
        if ball.get(f) is not None:
            ax.scatter([ball[f][0]], [ball[f][1]], c="white", edgecolors="black", linewidths=2, s=170, zorder=9)
            ax.text(ball[f][0] + 1.2, ball[f][1] + 1.0, "ball", fontsize=10, zorder=9)
        if tag == "start":
            ax.text(0.5, 0.05, f"{ro.name[runner]} starts his run {run['blind_angle']:.0f}° behind {ro.name[marker]}, outside his view",
                    transform=ax.transAxes, ha="center", fontsize=13, weight="bold", bbox=dict(fc="yellow", ec="black"))
        if tag in ("shot", "recon", "goal") and reconstruct_frames:
            ax.text(0.99, 0.01, "ball path after the shot is reconstructed as a straight line (tracking lost the ball); the goal is confirmed by match data",
                    transform=ax.transAxes, ha="right", fontsize=7.5, color="dimgray")
        if tag == "shot":
            ax.text(0.5, 0.05, f"SHOT  |  {ro.name[marker]} only turns as the ball reaches {ro.name[runner].split('. ')[-1]}: too late",
                    transform=ax.transAxes, ha="center", fontsize=14, weight="bold", color="white", bbox=dict(fc="black"))
        if tag == "goal":
            ax.text(0.5, 0.05, goal_label, transform=ax.transAxes, ha="center", fontsize=15, weight="bold", color="white", bbox=dict(fc="black"))
        ax.set_title(title, fontsize=13)
        ax.legend(handles=[
            Line2D([], [], marker="o", ls="", mfc="gold", mec="black", ms=12, label=f"{ro.name[runner]} (scorer)"),
            Line2D([], [], marker="o", ls="", mfc="crimson", mec="black", ms=12, label=f"{ro.name[marker]} (his marker)"),
            patches.Patch(color="orange", alpha=0.4, label="what the marker can see (head direction, pose data)"),
            Line2D([], [], color="goldenrod", ls="--", lw=3, label=f"{ro.name[runner].split('. ')[-1]}'s run"),
        ], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=10, framealpha=0.95)

    anim = animation.FuncAnimation(fig, draw, frames=len(seq), interval=100)
    anim.save(str(out_path), writer="pillow", fps=10)
    plt.close(fig)
    return out_path


BLUE = "#257de0"
GREY = "#c9c9c9"
INK = "#191919"
INK2 = "#666666"
RULE = "#d9d9d9"


def _figure(title, subtitle, note=None, size=(7.2, 4.4), extra_bottom=0.0):
    fig, ax = plt.subplots(figsize=size, dpi=150)
    lines = textwrap.wrap(note, 118) if note else []
    unit = 0.16 / size[1]
    fig.subplots_adjust(left=0.1, right=0.96, top=1 - 0.88 / size[1], bottom=(0.62 + extra_bottom) / size[1] + unit * len(lines))
    fig.text(0.03, 1 - 0.26 / size[1], title, fontsize=13.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.03, 1 - 0.55 / size[1], subtitle, fontsize=10, color=INK2, ha="left")
    if lines:
        fig.text(0.03, 0.1 / size[1], "\n".join(lines), fontsize=8, color=INK2, ha="left", va="bottom", linespacing=1.4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def bar_chart(labels, values, highlight, title, subtitle, xlabel, note=None, ns=None, ymax=None):
    fig, ax = _figure(title, subtitle, note, size=(7.2, 4.7), extra_bottom=0.25 if ns is not None else 0.0)
    x = np.arange(len(values))
    ax.bar(x, values, width=0.62, color=[BLUE if h else GREY for h in highlight], edgecolor="white", linewidth=2)
    top = ymax or max(values) * 1.18
    for i, v in enumerate(values):
        ax.text(i, v + top * 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold" if highlight[i] else "normal")
    ax.set_xticks(x, [f"{l}\nn = {n:,}" for l, n in zip(labels, ns)] if ns is not None else labels)
    ax.set_ylim(0, top)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10, labelpad=6)
    return fig, ax


def line_chart(labels, values, title, subtitle, xlabel, reference=None, reference_label=None, note=None, ylim=(0, 1)):
    fig, ax = _figure(title, subtitle, note)
    x = np.arange(len(values))
    if reference is not None:
        ax.axhline(reference, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(len(values) - 1 + 0.25, reference + 0.012, reference_label, ha="right", va="bottom", fontsize=9, color=INK2)
    ax.plot(x, values, color=BLUE, linewidth=2, zorder=3)
    ax.scatter(x, values, s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=4)
    for i, v in enumerate(values):
        if i in (0, len(values) - 1):
            ax.text(i, v + 0.035 * (ylim[1] - ylim[0]), f"{v:.0%}", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.4, len(values) - 0.6)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    return fig, ax


def forest(labels, ors, lows, highs, title, subtitle, note=None, highlight=None):
    fig, ax = _figure(title, subtitle, note, size=(7.2, 0.55 * len(labels) + 2.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(False)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    y = np.arange(len(labels))[::-1]
    ax.axvline(1, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    cols = [BLUE if (highlight is None or h) else "#9a9a9a" for h in (highlight or [True] * len(labels))]
    ax.hlines(y, lows, highs, color=cols, linewidth=2)
    ax.scatter(ors, y, s=64, color=cols, edgecolor="white", linewidth=2, zorder=3)
    for yi, o, h in zip(y, ors, highs):
        ax.text(h + 0.03, yi, f"{o:.2f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    ax.set_xlim(0.8, max(highs) + 0.25)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.spines["bottom"].set_color(INK2)
    ax.set_xlabel("odds ratio (1 = no effect)", color=INK2, fontsize=10)
    fig.subplots_adjust(left=0.34)
    return fig, ax


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
