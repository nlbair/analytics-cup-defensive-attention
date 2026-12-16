import hashlib
import json
import re
import time
import zipfile
from dataclasses import dataclass, field

import pandas as pd
import requests

from . import config as C

_FRAME_RE = re.compile(rb'^\{"frame": (\d+)')


def _path(match_id, kind):
    return C.DATA_DIR / f"{match_id}_{kind}"


def list_matches():
    r = requests.get(f"{C.SC_RAW}/matches.json", timeout=60)
    r.raise_for_status()
    return sorted(str(m["id"]) for m in r.json())


def cached_matches():
    return sorted({p.name.split("_")[0] for p in C.DATA_DIR.glob("*_meta.json")})


def download_match(match_id, session=None):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    s = session or requests.Session()
    base = f"{C.SC_RAW}/matches/{match_id}/{match_id}"
    tracking = _path(match_id, "tracking.parquet")
    if not tracking.exists():
        resp = s.get(f"{C.SC_MEDIA}/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl", timeout=900)
        resp.raise_for_status()
        records = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        if not records or "player_data" not in records[0]:
            raise RuntimeError(f"tracking for {match_id} is a Git LFS pointer, not data; it must come from media.githubusercontent.com")
        pd.json_normalize(records, "player_data", ["frame", "timestamp", "period", "possession", "ball_data"]).to_parquet(tracking)
    for kind, url in (("events.parquet", f"{base}_dynamic_events.csv"), ("phases.parquet", f"{base}_phases_of_play.csv")):
        p = _path(match_id, kind)
        if not p.exists():
            pd.read_csv(url).to_parquet(p)
    meta = _path(match_id, "meta.json")
    if not meta.exists():
        resp = s.get(f"{base}_match.json", timeout=60)
        resp.raise_for_status()
        meta.write_text(resp.text, encoding="utf-8")


def load_meta(match_id):
    return json.loads(_path(match_id, "meta.json").read_text(encoding="utf-8"))


def load_tracking(match_id, frames=None, columns=None):
    df = pd.read_parquet(_path(match_id, "tracking.parquet"), columns=columns)
    if frames is not None:
        df = df[df["frame"].isin(set(frames))]
    return df


def _load_all(kind, match_ids):
    ids = match_ids or cached_matches()
    return pd.concat([pd.read_parquet(_path(m, kind)).assign(match_id=m) for m in ids], ignore_index=True)


def load_events(match_ids=None):
    return _load_all("events.parquet", match_ids)


def load_phases(match_ids=None):
    return _load_all("phases.parquet", match_ids)


@dataclass
class Roster:
    match_id: str
    pitch_length: float
    pitch_width: float
    home_id: int
    away_id: int
    team: dict = field(default_factory=dict)
    name: dict = field(default_factory=dict)
    position: dict = field(default_factory=dict)
    goalkeepers: set = field(default_factory=set)


def roster(match_id):
    m = load_meta(match_id)
    r = Roster(match_id, m.get("pitch_length", 105), m.get("pitch_width", 68), m["home_team"]["id"], m["away_team"]["id"])
    for p in m["players"]:
        r.team[p["id"]] = p["team_id"]
        r.name[p["id"]] = p["short_name"]
        r.position[p["id"]] = p["player_role"]["position_group"]
        if p["player_role"]["name"] == "Goalkeeper":
            r.goalkeepers.add(p["id"])
    return r


def ball_xy(ball_data):
    if not isinstance(ball_data, dict) or ball_data.get("x") is None:
        return None
    return float(ball_data["x"]), float(ball_data["y"])


def load_aggregates(kind):
    p = C.DATA_DIR / f"aggregates_{kind}.csv"
    if not p.exists():
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        pd.read_csv(f"{C.SC_RAW}/aggregates/aus1league_{kind}aggregates_20242025.csv").to_csv(p, index=False)
    df = pd.read_csv(p)
    return df.sort_values("performance_count").drop_duplicates("player_id", keep="last")


def pose_path(match_id):
    return C.POSE_DIR / f"{match_id}.jsonl.zip"


def verify_pose(match_id):
    size, sha = C.POSE_FILES[match_id]
    p = pose_path(match_id)
    if not p.exists() or p.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest() == sha


def download_pose(match_id, attempts=5):
    C.POSE_DIR.mkdir(parents=True, exist_ok=True)
    size, _ = C.POSE_FILES[match_id]
    p = pose_path(match_id)
    for _ in range(attempts):
        have = p.stat().st_size if p.exists() else 0
        if have >= size:
            break
        try:
            req = requests.get(f"{C.POSE_BASE}/{match_id}.jsonl.zip", headers={"Range": f"bytes={have}-"}, stream=True, timeout=60)
            req.raise_for_status()
            with open(p, "ab") as f:
                for chunk in req.iter_content(1 << 20):
                    f.write(chunk)
        except requests.RequestException:
            time.sleep(5)
    if not verify_pose(match_id):
        raise RuntimeError(f"pose file for {match_id} failed its checksum; delete {p} and retry")
    return p


def iter_pose_frames(match_id, pose_frames):
    wanted = set(pose_frames)
    z = zipfile.ZipFile(pose_path(match_id))
    name = [i.filename for i in z.infolist() if not i.filename.startswith("__MACOSX")][0]
    with z.open(name) as f:
        for line in f:
            m = _FRAME_RE.match(line)
            if m and int(m.group(1)) in wanted:
                yield int(m.group(1)), json.loads(line)
