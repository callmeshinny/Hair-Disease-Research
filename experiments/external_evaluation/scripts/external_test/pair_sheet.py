"""Visual check sheet for (ext, kaggle) pairs: usage pair_sheet.py <mode> <out.jpg>
modes: posfail (spec d<=4 with SIFT<15), cand_d (candidate scalp images, same-class spec d<=10, stratified by d)"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import sys, csv, random, os, numpy as np
sys.path.insert(0, f"{EXT_SCRIPTS}")
from sift_verify import verify, verify2
from PIL import Image, ImageDraw, ImageFont, ImageOps
ROOT = f"{EXTERNAL_RAW}"
KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
z = np.load(f"{ROOT}/_dedup/distances_ext.npz"); S, R, EF, KF = z["EK_spec"], z["EK_rot"], z["ext_files"], z["kaggle_files"]
ep = lambda f: f if f.startswith("/") else f"{ROOT}/{f}"
kcls = np.array([f.split("/")[1] for f in KF])
lab = {r["file_path"]: r for r in csv.DictReader(open(f"{ROOT}/_filtered/labelled.csv"))}
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
mode, out = sys.argv[1], sys.argv[2]
pairs = []
if mode == "posfail":
    ii, jj = np.where(S <= 4); idx = list(range(len(ii))); rng.shuffle(idx)
    for k in idx:
        i, j = ii[k], jj[k]; v = verify(ep(EF[i]), f"{KD}/{KF[j]}")
        if v[0] < 15: pairs.append((i, j, v))
        if len(pairs) >= 16: break
elif mode.startswith("cand_d"):
    dd = int(mode[6:])
    cand = [i for i, f in enumerate(EF) if f in lab and lab[f]["location"] == "scalp"]
    pool = []
    for i in cand:
        c = lab[EF[i]]["mapped_class"]; m = (kcls == c) & (S[i] == dd)
        for j in np.where(m)[0]: pool.append((i, j))
    rng.shuffle(pool)
    for i, j in pool[:16]: pairs.append((i, j, verify(ep(EF[i]), f"{KD}/{KF[j]}")))
    print("pool size", len(pool), "unique ext", len({p[0] for p in pool}))
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
T = 200; sheet = Image.new("RGB", (4 * 2 * T + 3 * 10, 4 * (T + 34)), "white"); d = ImageDraw.Draw(sheet)
for n, (i, j, v) in enumerate(pairs):
    x0 = (n % 4) * (2 * T + 10); y0 = (n // 4) * (T + 34)
    for k, p in enumerate((ep(EF[i]), f"{KD}/{KF[j]}")):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((T - 4, T - 4))
        sheet.paste(im, (x0 + k * T + (T - im.width) // 2, y0 + 2))
    d.text((x0 + 2, y0 + T), f"P{n+1} d={S[i,j]} rot={R[i,j]} sift={v[0]}/{min(v[1],v[2]):.2f}", fill="black", font=font)
    d.text((x0 + 2, y0 + T + 15), f"{os.path.basename(EF[i])[:24]} | {KF[j].split('/')[1][:14]}", fill="gray", font=font)
import json; json.dump([(int(i),int(j),list(v),list(verify2(ep(EF[i]), f"{KD}/{KF[j]}"))) for i,j,v in pairs], open(out.replace(".jpg",".json"),"w"))
sheet.save(out, quality=85); print("saved", len(pairs))
sys.stdout.flush(); os._exit(0)
