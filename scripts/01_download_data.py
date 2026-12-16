import _common
from attention import config as C
from attention import data

C.ensure_dirs()
ids = data.list_matches()
print(f"{len(ids)} matches listed by SkillCorner")
for m in ids:
    data.download_match(m)
    print("match", m, "ready")
for kind in ("obr", "passing", "physical"):
    print("aggregates", kind, data.load_aggregates(kind).shape)
for m in C.POSE_FILES:
    if data.verify_pose(m):
        print("pose", m, "already downloaded and verified")
    else:
        print("pose", m, "downloading (about 630 MB)")
        data.download_pose(m)
        print("pose", m, "verified")
