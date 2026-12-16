import math

import numpy as np

from . import config as C


def side_sign(attacking_side):
    return -1.0 if attacking_side == "right_to_left" else 1.0


def wrap_deg(a):
    out = (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0
    return float(out) if out.ndim == 0 else out


def heading_deg(dx, dy):
    return math.degrees(math.atan2(dy, dx))


def vertex_angle(vertex, a, b):
    v1 = np.array([a[0] - vertex[0], a[1] - vertex[1]], dtype=float)
    v2 = np.array([b[0] - vertex[0], b[1] - vertex[1]], dtype=float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1.0, 1.0))))


def tracking_to_pose_frame(frame):
    return int(math.floor(frame * C.POSE_FPS / C.TRACKING_FPS + 0.5))


def pose_to_tracking_frame(pose_frame):
    return int(math.floor(pose_frame * C.TRACKING_FPS / C.POSE_FPS + 0.5))


def in_attacking_box(x, y, pitch_length):
    return (x >= pitch_length / 2 - C.BOX_DEPTH_M) & (np.abs(y) <= C.BOX_HALF_WIDTH_M)


def is_goal_side(defender_x, attacker_x):
    return defender_x > attacker_x
