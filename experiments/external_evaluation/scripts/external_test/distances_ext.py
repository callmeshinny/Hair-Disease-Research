"""pHash distance matrices (uint8):
  EK_spec  ext x kaggle : crops x mirror (81x2), both directions  (the specified method)
  EK_rot   ext x kaggle : rotated inner crops of the ext image (+-10..40 deg, x mirror) vs kaggle full / inner .1 / inner .2
  EE_spec, EE_rot ext x ext, same definitions (symmetrised)
Kaggle hashes reused from fitzpatrick17k_check/duplicate_audit/hashes_all.npz (same algorithm, padding stripped)."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import itertools, time
import numpy as np
from multiprocessing import Pool

ROOT = f"{EXTERNAL_RAW}"
K = np.load(f"{FITZ_DIR}/duplicate_audit/hashes_all.npz")
E = np.load(f"{ROOT}/_dedup/hashes_external.npz")
G = (0, .1, .2); CROPS = list(itertools.product(G, G, G, G))
c1, c2 = CROPS.index((.1, .1, .1, .1)), CROPS.index((.2, .2, .2, .2))
KH, EH, ER = K["H"], E["H"], E["HR"]


def targets(H):  # full, inner .1, inner .2 (no mirror) -> (n,3)
    return np.stack([H[:, 0, 0], H[:, c1, 0], H[:, c2, 0]], 1)


KT, ET = targets(KH), targets(EH)
KF, EF = KH.reshape(len(KH), -1), EH.reshape(len(EH), -1)
ERF = ER.reshape(len(ER), -1)


def row(i, T_full, Tflat, TT):
    # spec: ext crops/mirror vs target full content; target crops/mirror vs ext full content
    a = np.bitwise_count(EF[i][:, None] ^ T_full[None, :]).min(0)
    b = np.bitwise_count(Tflat ^ EH[i, 0, 0]).min(1)
    spec = np.minimum(a, b)
    r = np.bitwise_count(ERF[i][:, None, None] ^ TT[None, :, :]).min((0, 2))
    return spec.astype(np.uint8), r.astype(np.uint8)


def row_k(i): return row(i, KH[:, 0, 0], KF, KT)
def row_e(i): return row(i, EH[:, 0, 0], EF, ET)


if __name__ == "__main__":
    t0 = time.time(); n = len(EH)
    with Pool(8) as p:
        rk = p.map(row_k, range(n), chunksize=32)
    print("EK done", f"{time.time()-t0:.0f}s", flush=True)
    with Pool(8) as p:
        re_ = p.map(row_e, range(n), chunksize=32)
    EE_spec = np.stack([x[0] for x in re_]); EE_rot = np.stack([x[1] for x in re_])
    EE_spec = np.minimum(EE_spec, EE_spec.T); EE_rot = np.minimum(EE_rot, EE_rot.T)
    np.savez_compressed(f"{ROOT}/_dedup/distances_ext.npz",
                        EK_spec=np.stack([x[0] for x in rk]), EK_rot=np.stack([x[1] for x in rk]),
                        EE_spec=EE_spec, EE_rot=EE_rot, ext_files=E["files"], kaggle_files=K["files"])
    print("done", f"{time.time()-t0:.0f}s")
