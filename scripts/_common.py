import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import config as C


def save_json(obj, name):
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p = C.RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    return p


def load_json(name):
    return json.loads((C.RESULTS_DIR / name).read_text(encoding="utf-8"))
