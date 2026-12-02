"""Hash every external image (all_images.csv + Fitzpatrick review-scalp candidates), same pHash as the
earlier audit (imagehash algorithm, black padding stripped):
  H   (n, 81 crops, 2 mirror)  - crop grid {0,.1,.2}^4, identical to duplicate_audit/hash_all.py
  HR  (n, 8 rotations x 27 inner crops x 2 mirror) - rotations +-10,20,30,40 deg, inner crops of the
      inscribed rectangle (scales .5/.65/.8 x 9 positions) to catch rotated/zoomed augmented copies."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, itertools, math, sys, time
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageOps
from scipy.fftpack import dct

ROOT = f"{EXTERNAL_RAW}"
G = (0, .1, .2)
CROPS = list(itertools.product(G, G, G, G))
ROTS = [10, -10, 20, -20, 30, -30, 40, -40]
SC = (.5, .65, .8); POS = (0, .5, 1)


def strip_pad(a):
    g = a.mean(2); rows = np.where(g.max(1) > 12)[0]; cols = np.where(g.max(0) > 12)[0]
    if len(rows) < 8 or len(cols) < 8: return a
    return a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def grey32(im): return np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float64)


def bits(stack):
    d = dct(dct(stack, axis=1), axis=2)[:, :8, :8].reshape(len(stack), 64)
    b = d > np.median(d, axis=1, keepdims=True)
    return np.packbits(b, axis=1).view('>u8').ravel().astype(np.uint64)


def inscribed(w, h, deg):
    # largest axis-aligned rectangle inside a w x h image rotated by deg
    a = math.radians(abs(deg)); sa, ca = math.sin(a), math.cos(a)
    long_, short = max(w, h), min(w, h)
    if short <= 2 * sa * ca * long_ or abs(sa - ca) < 1e-10:
        x = .5 * short; wr, hr = (x / sa, x / ca) if w >= h else (x / ca, x / sa)
    else:
        c2 = ca * ca - sa * sa; wr, hr = (w * ca - h * sa) / c2, (h * ca - w * sa) / c2
    return wr, hr


def one(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    im = Image.fromarray(strip_pad(np.asarray(im)))
    if max(im.size) > 600: im.thumbnail((600, 600), Image.LANCZOS)
    W, H = im.size; st = []
    for (t, b, l, r) in CROPS:
        g = grey32(im.crop((int(l * W), int(t * H), W - int(r * W), H - int(b * H)))); st += [g, g[:, ::-1]]
    h81 = bits(np.stack(st)).reshape(len(CROPS), 2)
    st = []
    for deg in ROTS:
        R = im.rotate(deg, resample=Image.BILINEAR, expand=True)
        wr, hr = inscribed(W, H, deg); cx, cy = R.size[0] / 2, R.size[1] / 2
        x0, y0 = cx - wr / 2, cy - hr / 2
        for s in SC:
            cw, ch = wr * s, hr * s
            for px in POS:
                for py in POS:
                    x = x0 + px * (wr - cw); y = y0 + py * (hr - ch)
                    g = grey32(R.crop((int(x), int(y), int(x + cw), int(y + ch)))); st += [g, g[:, ::-1]]
    hr_ = bits(np.stack(st)).reshape(len(ROTS) * len(SC) * 9, 2)
    return h81, hr_


if __name__ == "__main__":
    files = [r["file_path"] for r in csv.DictReader(open(f"{ROOT}/all_images.csv"))]
    srcs = [r["source"] for r in csv.DictReader(open(f"{ROOT}/all_images.csv"))]
    md5s = [r["md5"] for r in csv.DictReader(open(f"{ROOT}/all_images.csv"))]
    for c in csv.DictReader(open(f"{ROOT}/_filtered/candidates.csv")):
        if c["file_path"].startswith("/"):
            files.append(c["file_path"]); srcs.append(c["source"]); md5s.append(c["md5"])
    paths = [f if f.startswith("/") else f"{ROOT}/{f}" for f in files]
    t0 = time.time()
    with Pool(8) as p:
        res = p.map(one, paths, chunksize=16)
    H = np.stack([r[0] for r in res]); HR = np.stack([r[1] for r in res])
    np.savez(f"{ROOT}/_dedup/hashes_external.npz", files=np.array(files), sources=np.array(srcs), md5=np.array(md5s), H=H, HR=HR)
    print("done", H.shape, HR.shape, f"{time.time() - t0:.0f}s")
