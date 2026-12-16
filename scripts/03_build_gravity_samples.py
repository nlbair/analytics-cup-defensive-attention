import time
import _common
from attention import config as C
from attention import data, gravity

C.ensure_dirs()
t0 = time.time()
s = gravity.build_samples(data.load_phases())
s["exp_context"], r2a = gravity.expected_pressure(s, gravity.FEATURES)
s["exp_teammates"], r2b = gravity.expected_pressure(s, gravity.FEATURES_TEAMMATES)
s["gravity_context"] = s["pressure"] - s["exp_context"]
s["gravity_teammates"] = s["pressure"] - s["exp_teammates"]
s.to_parquet(C.WORK_DIR / "gravity_samples.parquet")
_common.save_json({"n_samples": len(s), "n_players": int(s["player_id"].nunique()), "r2_context": r2a, "r2_teammates": r2b}, "gravity_model.json")
print(f"{len(s)} attacker samples, held-out R2 {r2a:.3f} / {r2b:.3f}, {time.time() - t0:.0f}s")
