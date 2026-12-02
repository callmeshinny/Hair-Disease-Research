"""Part 1B: duplicate decisions (resumable version, 2026-12-02; previous version kept as dedup_v1.py).
Rules (pHash distances from distances_ext.npz; dmin = min(spec, rot)):
  same class & spec d<=10                              -> duplicate (user rule, no verification)
  same class d 11-12, any cross-class/unmapped pair d<=12,
  and rotation-only hits (rot<=12)                     -> duplicate only if SIFT+RANSAC affine+warp NCC confirms
                                                          (inliers>=5 and NCC>=0.4; calibrated on 48 visually labelled pairs)
  identical md5                                        -> duplicate
Pairs verified (to bound cost): every scalp candidate vs its 15 nearest Kaggle and 15 nearest external images (dmin<=12);
every Kaggle image vs its 3 nearest external images (dmin<=12); every Roboflow image vs its 3 nearest Kaggle images.

Resumability:
  * SIFT results are appended chunk by chunk to _dedup/verify_progress.csv (flushed + fsynced per chunk).
    On restart, pairs already in that file are skipped; a cut-off last line is dropped.
  * Large arrays are loaded only in the main process; workers receive file paths only.
  * Final outputs are written to *.tmp and renamed: _dedup/pairs_verified.csv, _dedup/auto_ek_pairs.npy
Progress/ETA: _dedup/dedup.log"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, os, sys, time
from collections import Counter, defaultdict

ROOT = f"{EXTERNAL_RAW}"
KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
SCRIPTS = f"{ROOT}/_scripts"
PROG = f"{ROOT}/_dedup/verify_progress.csv"
LOG = f"{ROOT}/_dedup/dedup.log"
NCC_T, INL_T = 0.4, 5
CHUNK = 400
WORKERS = 8


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())


def work_chunk(chunk):
    """Worker: chunk = list of (kind, a, b, pathA, pathB). Returns list of (kind, a, b, n, ncc, flip)."""
    if SCRIPTS not in sys.path: sys.path.insert(0, SCRIPTS)
    from sift_verify import verify2
    out = []
    for kind, a, b, pa, pb in chunk:
        try:
            n, ncc, fl = verify2(pa, pb)
        except Exception:
            n, ncc, fl = -1, -1.0, False
        out.append((kind, a, b, n, ncc, fl))
    return out


def read_progress():
    """Return {(kind,a,b): (n, ncc, flip)}; drop a truncated final line (rewritten via tmp + rename)."""
    done = {}
    if not os.path.exists(PROG): return done
    raw = open(PROG, "rb").read()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        with open(PROG + ".tmp", "wb") as fh: fh.write(raw); fh.flush(); os.fsync(fh.fileno())
        os.replace(PROG + ".tmp", PROG)
        log("progress file: dropped a truncated last line")
    for row in csv.reader(raw.decode().splitlines()[1:]):
        if len(row) != 6: continue
        try:
            done[(row[0], int(row[1]), int(row[2]))] = (int(row[3]), float(row[4]), row[5] == "True")
        except ValueError:
            continue
    return done


def main():
    import numpy as np
    from multiprocessing import Pool
    z = np.load(f"{ROOT}/_dedup/distances_ext.npz")
    S, R, ES, ER = z["EK_spec"], z["EK_rot"], z["EE_spec"], z["EE_rot"]
    EF, KF = z["ext_files"], z["kaggle_files"]
    h = np.load(f"{ROOT}/_dedup/hashes_external.npz"); SRC, MD5 = h["sources"], h["md5"]
    assert list(h["files"]) == list(EF), "hash file and distance file disagree"
    D = np.minimum(S, R); DE = np.minimum(ES, ER); np.fill_diagonal(DE, 99)
    lab = {r["file_path"]: r for r in csv.DictReader(open(f"{ROOT}/_filtered/labelled.csv"))}
    allimg = {r["file_path"]: r for r in csv.DictReader(open(f"{ROOT}/all_images.csv"))}
    kcls = np.array([f.split("/")[1] for f in KF])

    def ecls(f):
        if f in lab: return lab[f]["mapped_class"]
        r = allimg.get(f, {}); return "src:" + (r.get("original_label") or r.get("source", ""))

    ECL = np.array([ecls(f) for f in EF])
    cand = np.array([f in lab and lab[f]["include_candidate"] == "yes" for f in EF])
    rob = np.array([s.startswith("Roboflow") for s in SRC])
    ep = lambda f: f if f.startswith("/") else f"{ROOT}/{f}"

    ek, ee = set(), set()
    for i in np.where(cand)[0]:
        for j in np.argsort(D[i], kind="stable")[:15]:
            if D[i, j] <= 12: ek.add((int(i), int(j)))
        for k in np.argsort(DE[i], kind="stable")[:15]:
            if DE[i, k] <= 12 and not (rob[i] and rob[k]): ee.add((int(min(i, k)), int(max(i, k))))
    for j in range(len(KF)):
        for i in np.argsort(D[:, j], kind="stable")[:3]:
            if D[i, j] <= 12: ek.add((int(i), int(j)))
    for i in np.where(rob)[0]:
        for j in np.argsort(D[i], kind="stable")[:3]:
            if D[i, j] <= 12: ek.add((int(i), int(j)))
    jobs = [("EK", i, j, ep(EF[i]), f"{KD}/{KF[j]}") for i, j in ek] + [("EE", i, k, ep(EF[i]), ep(EF[k])) for i, k in ee]
    jobs.sort(key=lambda x: (x[3], x[0], x[1], x[2]))  # grouped by image A for the feature cache

    done = read_progress()
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    log(f"pairs to verify: ext-kaggle {len(ek)} ext-ext {len(ee)} total {len(jobs)}; already done {len(jobs) - len(todo)}; remaining {len(todo)}")

    if todo:
        new = not os.path.exists(PROG)
        fh = open(PROG, "a", newline="")
        w = csv.writer(fh)
        if new: w.writerow(["kind", "a", "b", "n", "ncc", "flip"]); fh.flush()
        chunks = [todo[s:s + CHUNK] for s in range(0, len(todo), CHUNK)]
        t0 = time.time(); ndone = 0
        with Pool(WORKERS) as p:
            for ci, res in enumerate(p.imap_unordered(work_chunk, chunks, chunksize=1), 1):
                w.writerows(res); fh.flush(); os.fsync(fh.fileno())
                for kind, a, b, n, ncc, fl in res: done[(kind, a, b)] = (n, ncc, fl)
                ndone += len(res); el = time.time() - t0; rate = ndone / el
                log(f"chunk {ci}/{len(chunks)}: {ndone}/{len(todo)} pairs, {el:.0f}s elapsed, {rate:.1f} pairs/s, "
                    f"ETA {(len(todo) - ndone) / rate / 60:.1f} min")
        fh.close()
        log(f"verified {ndone} pairs in {time.time() - t0:.0f}s")

    rows = []
    for kind, a, b, _, _ in jobs:
        n, ncc, fl = done[(kind, a, b)]
        if kind == "EK":
            same = ECL[a] == kcls[b]; spec = int(S[a, b]); rot = int(R[a, b]); other = KF[b]; ocls = kcls[b]
        else:
            same = ECL[a] == ECL[b]; spec = int(ES[a, b]); rot = int(ER[a, b]); other = EF[b]; ocls = ECL[b]
        ver = n >= INL_T and ncc >= NCC_T
        auto = bool(same and spec <= 10)
        md5same = kind == "EE" and MD5[a] == MD5[b]
        rows.append(dict(kind=kind, ext=EF[a], ext_source=SRC[a], ext_class=ECL[a], other=other,
                         other_source=("Kaggle " + KF[b].split("/")[0]) if kind == "EK" else SRC[b], other_class=ocls,
                         same_class=bool(same), spec_d=spec, rot_d=rot, sift_inliers=n, ncc=round(ncc, 3), flipped=fl,
                         verified=bool(ver), md5_identical=bool(md5same), duplicate=bool(auto or ver or md5same),
                         reason="same-class spec<=10" if auto else ("md5" if md5same else ("SIFT+NCC" if ver else ""))))
    # identical md5 pairs that were not in the candidate lists
    g = defaultdict(list)
    for i, m in enumerate(MD5): g[m].append(i)
    have = {(r["ext"], r["other"]) for r in rows}
    for m, idx in g.items():
        for x in idx:
            for y in idx:
                if x < y and (EF[x], EF[y]) not in have:
                    rows.append(dict(kind="EE", ext=EF[x], ext_source=SRC[x], ext_class=ECL[x], other=EF[y], other_source=SRC[y],
                                     other_class=ECL[y], same_class=bool(ECL[x] == ECL[y]), spec_d=int(ES[x, y]), rot_d=int(ER[x, y]),
                                     sift_inliers="", ncc="", flipped="", verified="", md5_identical=True, duplicate=True, reason="md5"))
    out = f"{ROOT}/_dedup/pairs_verified.csv"
    with open(out + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); fh.flush(); os.fsync(fh.fileno())
    os.replace(out + ".tmp", out)
    # all auto same-class spec<=10 ext-kaggle pairs for candidates (complete, not only top-15)
    auto = [(i, j) for i in np.where(cand)[0] for j in np.where((S[i] <= 10) & (kcls == ECL[i]))[0]]
    out2 = f"{ROOT}/_dedup/auto_ek_pairs.npy"
    with open(out2 + ".tmp", "wb") as fh:
        np.save(fh, np.array(auto, dtype=np.int64).reshape(-1, 2)); fh.flush(); os.fsync(fh.fileno())
    os.replace(out2 + ".tmp", out2)
    log(f"wrote pairs_verified.csv ({len(rows)} rows), auto_ek_pairs.npy ({len(auto)} pairs)")
    log(str(Counter((r["kind"], r["reason"]) for r in rows)))
    log("DONE")


if __name__ == "__main__":
    main()
