# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import numpy as np, sys
from PIL import Image, ImageDraw
DATA = f"{PROJECT_DIR}/data_processed/dataset_224_v3/"
z = np.load(sys.argv[1]); D, T, V = z['D'], z['test'], z['trainval']
tc = np.array([f.split('/')[1] for f in T]); vc = np.array([f.split('/')[1] for f in V])
Ds = np.where(tc[:, None] == vc[None, :], D, 99); best = Ds.argmin(1); md = Ds.min(1)
levels = [int(x) for x in sys.argv[3].split(',')]; n = int(sys.argv[4]); rng = np.random.default_rng(int(sys.argv[5]))
pairs = []
for L in levels:
    idx = np.where(md == L)[0]; pairs += [(L, i) for i in rng.choice(idx, min(n, len(idx)), replace=False)]
T_ = 120; cols = 4; rows = (len(pairs) + cols - 1) // cols
s = Image.new('RGB', (cols * (2 * T_ + 14), rows * (T_ + 16)), 'white'); d = ImageDraw.Draw(s)
for k, (L, i) in enumerate(pairs):
    x, y = (k % cols) * (2 * T_ + 14), (k // cols) * (T_ + 16)
    d.text((x + 2, y + 1), f"P{k+1} d={L} {tc[i][:10]}", fill='black')
    for j, p in enumerate([T[i], V[best[i]]]):
        im = Image.open(DATA + p).convert('RGB'); im.thumbnail((T_, T_)); s.paste(im, (x + j * (T_ + 2), y + 14))
s.save(sys.argv[2]); print(len(pairs))
with open(sys.argv[2] + '.txt', 'w') as f:
    for k, (L, i) in enumerate(pairs): f.write(f"P{k+1}\t{L}\t{T[i]}\t{V[best[i]]}\n")
