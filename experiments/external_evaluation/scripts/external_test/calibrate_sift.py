"""Calibrate SIFT inlier threshold on ext-vs-Kaggle pairs: near-certain duplicates (spec d<=4) vs
clear non-duplicates (spec d 22-26, rot d >= 18), plus a sample of the uncertain band for a visual sheet."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import sys, random, numpy as np
sys.path.insert(0, f"{EXT_SCRIPTS}")
from sift_verify import verify
ROOT = f"{EXTERNAL_RAW}"
KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
z = np.load(f"{ROOT}/_dedup/distances_ext.npz")
S, R, EF, KF = z["EK_spec"], z["EK_rot"], z["ext_files"], z["kaggle_files"]
ep = lambda f: f if f.startswith("/") else f"{ROOT}/{f}"
rng = random.Random(1)
pos = list(zip(*np.where(S <= 4))); rng.shuffle(pos)
neg = list(zip(*np.where((S >= 22) & (S <= 26) & (R >= 18)))); rng.shuffle(neg)
for name, pairs in (("pos d<=4", pos[:60]), ("neg d22-26", neg[:200])):
    res = [verify(ep(EF[i]), f"{KD}/{KF[j]}") for i, j in pairs]
    n = np.array([r[0] for r in res]); s = np.array([min(r[1], r[2]) for r in res])
    print(name, len(res), "inliers pctl 5/50/95:", np.percentile(n, [5, 50, 95]), "max", n.max(),
          "spread median", np.median(s).round(3))
    for t in (10, 15, 20, 25, 30):
        print(f"   inliers>={t} & spread>=.05: {np.mean((n >= t) & (s >= .05)):.2f}")
