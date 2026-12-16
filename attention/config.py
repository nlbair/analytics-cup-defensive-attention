import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ATTENTION_DATA_DIR", ROOT / "data" / "skillcorner"))
POSE_DIR = Path(os.environ.get("ATTENTION_POSE_DIR", ROOT / "data" / "pose"))
WORK_DIR = ROOT / "work"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SC_RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
SC_MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
POSE_BASE = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw"
POSE_FILES = {
    "1925299": (623408231, "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
    "1996435": (644327811, "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"),
}

TRACKING_FPS = 10
POSE_FPS = 25
BLIND_ANGLE_DEG = 90.0
VIEW_HALF_ANGLE_DEG = 60.0
HEAD_MAX_ERR_CM = 15.0
HEAD_MIN_LEN_M = 0.03
SHOULDER_WIDTH_M = (0.15, 0.60)
PRESSURE_RADIUS_M = 20.0
GRAVITY_STEP_FRAMES = 20
LEAN_MAX_DIST_M = 30.0
BOX_DEPTH_M = 16.5
BOX_HALF_WIDTH_M = 20.16


def ensure_dirs():
    for d in (DATA_DIR, POSE_DIR, WORK_DIR, RESULTS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
