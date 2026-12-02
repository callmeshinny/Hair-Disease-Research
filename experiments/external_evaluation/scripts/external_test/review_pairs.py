"""Part 1B-review (2026-12-02): strict duplicate rule + visual review of weak-evidence pairs. Resume-safe.
Strict rule: duplicate = identical md5 OR (SIFT inliers >= 8 AND NCC >= 0.6).
Weak pairs = pairs that were duplicates under the old rule (same-class spec<=10, or SIFT>=5 & NCC>=0.4) but fail the strict
rule. They are reviewed by eye (decisions in _dedup/review/decisions.csv: pair_id, decision same|different, note).

Steps (each skips work already on disk):
  extra   SIFT-verify auto same-class d<=10 candidate pairs that dedup.py never verified -> _dedup/review/verify_extra.csv
  list    build the review list -> _dedup/review/review_pairs.csv (deterministic order)
  sheets  render sheets of 16 pairs -> _dedup/review/sheets/sheet_NNN.jpg (tmp + rename; existing sheets skipped)
  final   merge everything -> _dedup/pairs_final.csv (column duplicate_final), refuses if any review decision is missing
Usage: python -I review_pairs.py extra|list|sheets|final"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, os, sys, time
from collections import Counter

ROOT = f"{EXTERNAL_RAW}"
KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
RV = f"{ROOT}/_dedup/review"
SCRIPTS = f"{ROOT}/_scripts"
ep = lambda f: f if f.startswith("/") else f"{ROOT}/{f}"
kp = lambda f: f"{KD}/{f}"
PER_SHEET = 16


def strict(n, ncc, md5=False):
    if md5: return True
    try: return int(n) >= 8 and float(ncc) >= 0.6
    except (TypeError, ValueError): return False


def wcsv(path, rows, cols):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def load_extra():
    p = f"{RV}/verify_extra.csv"
    if not os.path.exists(p): return {}
    out = {}
    for r in csv.DictReader(open(p)):
        if r.get("ncc") not in (None, ""): out[(r["ext"], r["other"])] = r
    return out


def work(job):
    if SCRIPTS not in sys.path: sys.path.insert(0, SCRIPTS)
    from sift_verify import verify2
    try: n, ncc, fl = verify2(ep(job[0]), kp(job[1]))
    except Exception: n, ncc, fl = -1, -1.0, False
    return job + (n, ncc, fl)


def step_extra():
    import numpy as np
    from multiprocessing import Pool
    z = np.load(f"{ROOT}/_dedup/distances_ext.npz"); EF, KF, S, Rr = list(z["ext_files"]), list(z["kaggle_files"]), z["EK_spec"], z["EK_rot"]
    have = {(r["ext"], r["other"]) for r in csv.DictReader(open(f"{ROOT}/_dedup/pairs_verified.csv")) if r["kind"] == "EK"}
    done = load_extra()
    auto = np.load(f"{ROOT}/_dedup/auto_ek_pairs.npy")
    jobs = sorted({(EF[i], KF[j], int(S[i, j]), int(Rr[i, j])) for i, j in auto if (EF[i], KF[j]) not in have})
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print("extra auto pairs", len(jobs), "todo", len(todo), flush=True)
    p = f"{RV}/verify_extra.csv"; new = not os.path.exists(p)
    with open(p, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(["ext", "other", "spec_d", "rot_d", "sift_inliers", "ncc", "flipped"])
        with Pool(8) as pool:
            for k, r in enumerate(pool.imap_unordered(work, todo, chunksize=4), 1):
                w.writerow(r); fh.flush()
                if k % 32 == 0: os.fsync(fh.fileno())
        fh.flush(); os.fsync(fh.fileno())
    print("done", flush=True)


def all_pairs():
    """Every old-rule duplicate pair (pairs_verified + extra auto pairs) with strict flag."""
    import numpy as np
    lab = {r["file_path"]: r for r in csv.DictReader(open(f"{ROOT}/_filtered/labelled.csv"))}
    P = list(csv.DictReader(open(f"{ROOT}/_dedup/pairs_verified.csv")))
    out = []
    for r in P:
        r["md5_identical"] = r["md5_identical"] == "True"; r["old_duplicate"] = r["duplicate"] == "True"
        r["strict"] = strict(r["sift_inliers"], r["ncc"], r["md5_identical"]); out.append(r)
    ex = load_extra()
    z = np.load(f"{ROOT}/_dedup/distances_ext.npz"); EF = list(z["ext_files"])
    h = np.load(f"{ROOT}/_dedup/hashes_external.npz"); SRC = dict(zip(EF, h["sources"]))
    for (e, k), r in ex.items():
        out.append(dict(kind="EK", ext=e, ext_source=SRC[e], ext_class=lab[e]["mapped_class"], other=k, other_source="Kaggle " + k.split("/")[0],
                        other_class=k.split("/")[1], same_class=True, spec_d=r["spec_d"], rot_d=r["rot_d"], sift_inliers=r["sift_inliers"],
                        ncc=round(float(r["ncc"]), 3), flipped=r["flipped"], verified=strict(r["sift_inliers"], r["ncc"]),
                        md5_identical=False, old_duplicate=True, reason="same-class spec<=10 (auto, verified later)",
                        strict=strict(r["sift_inliers"], r["ncc"])))
    return out, lab


def step_list():
    P, lab = all_pairs()
    cand = {f for f, r in lab.items() if r["include_candidate"] == "yes"}
    se = {r["ext"] for r in P if r["kind"] == "EK" and r["strict"]}
    sk = {r["other"] for r in P if r["kind"] == "EK" and r["strict"]}
    weak = [r for r in P if r["old_duplicate"] and not r["strict"]]
    rows = []
    for r in weak:
        if r["kind"] == "EK":
            if r["ext"] in se and r["other"] in sk: continue  # cannot change any count
            why = ("candidate" if r["ext"] in cand else "origin table") + (" + roboflow" if r["ext_source"].startswith("Roboflow") else "")
        else:
            if not (r["ext"] in cand or r["other"] in cand): continue
            why = "ext-ext group (candidate)"
        rows.append(dict(kind=r["kind"], ext=r["ext"], ext_source=r["ext_source"], ext_class=r["ext_class"], other=r["other"],
                         other_source=r["other_source"], other_class=r["other_class"], spec_d=r["spec_d"], rot_d=r["rot_d"],
                         sift_inliers=r["sift_inliers"], ncc=r["ncc"], old_reason=r["reason"], why_reviewed=why))
    rows.sort(key=lambda r: (r["kind"], r["ext"], r["other"]))
    for i, r in enumerate(rows, 1): r["pair_id"] = f"R{i:04d}"
    cols = ["pair_id", "kind", "ext", "ext_source", "ext_class", "other", "other_source", "other_class", "spec_d", "rot_d",
            "sift_inliers", "ncc", "old_reason", "why_reviewed"]
    p = f"{RV}/review_pairs.csv"
    if os.path.exists(p):
        old = [(r["kind"], r["ext"], r["other"]) for r in csv.DictReader(open(p))]
        if old != [(r["kind"], r["ext"], r["other"]) for r in rows]:
            sys.exit("review_pairs.csv exists with a different list - refusing to renumber (decisions would be misaligned)")
        print("review list unchanged:", len(rows)); return
    wcsv(p, rows, cols)
    print("review pairs:", len(rows), Counter((r["kind"], r["why_reviewed"]) for r in rows))


def step_sheets():
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12)
    rows = list(csv.DictReader(open(f"{RV}/review_pairs.csv")))
    os.makedirs(f"{RV}/sheets", exist_ok=True)
    T = 180
    for s in range(0, len(rows), PER_SHEET):
        out = f"{RV}/sheets/sheet_{s // PER_SHEET + 1:03d}.jpg"
        if os.path.exists(out): continue
        chunk = rows[s:s + PER_SHEET]
        im = Image.new("RGB", (4 * T + 8, ((len(chunk) + 1) // 2) * (T + 18) + 4), "white"); d = ImageDraw.Draw(im)
        for n, r in enumerate(chunk):
            x = (n % 2) * (2 * T + 8); y = (n // 2) * (T + 18)
            pb = kp(r["other"]) if r["kind"] == "EK" else ep(r["other"])
            for k, p in enumerate((ep(r["ext"]), pb)):
                t = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); t.thumbnail((T - 4, T - 4)); im.paste(t, (x + k * T + 2, y + 2))
            d.rectangle([x, y, x + 2 * T - 1, y + T - 1], outline="black")
            d.text((x + 3, y + T), f"{r['pair_id']} {r['kind']} d={r['spec_d']}/{r['rot_d']} n={r['sift_inliers']} ncc={r['ncc']}", fill="black", font=font)
        tmp = out[:-4] + ".tmp.jpg"; im.save(tmp, quality=88); os.replace(tmp, out)
    print("sheets:", len(os.listdir(f"{RV}/sheets")))


def read_decisions():
    p = f"{RV}/decisions.csv"
    if not os.path.exists(p): return {}
    return {r["pair_id"]: r for r in csv.DictReader(open(p)) if r.get("decision") in ("same", "different")}


def step_final():
    P, lab = all_pairs()
    rv = {(r["kind"], r["ext"], r["other"]): r["pair_id"] for r in csv.DictReader(open(f"{RV}/review_pairs.csv"))}
    dec = read_decisions()
    missing = [pid for pid in rv.values() if pid not in dec]
    if missing: sys.exit(f"{len(missing)} review decisions missing, e.g. {missing[:5]}")
    for r in P:
        pid = rv.get((r["kind"], r["ext"], r["other"]))
        if r["strict"]: r["duplicate_final"], r["final_reason"] = True, ("md5" if r["md5_identical"] else "strict SIFT (n>=8, NCC>=0.6)")
        elif pid:
            same = dec[pid]["decision"] == "same"
            r["duplicate_final"], r["final_reason"] = same, f"visual review {pid}: {dec[pid]['decision']}"
        elif r["old_duplicate"]: r["duplicate_final"], r["final_reason"] = False, "weak evidence, not reviewed (cannot change any count)"
        else: r["duplicate_final"], r["final_reason"] = False, ""
        r["review_id"] = pid or ""
    cols = ["kind", "ext", "ext_source", "ext_class", "other", "other_source", "other_class", "same_class", "spec_d", "rot_d",
            "sift_inliers", "ncc", "flipped", "md5_identical", "old_duplicate", "reason", "strict", "review_id", "duplicate_final", "final_reason"]
    wcsv(f"{ROOT}/_dedup/pairs_final.csv", P, cols)
    print("pairs_final:", len(P), Counter((r["kind"], r["final_reason"].split(" R")[0].split(":")[0] if r["final_reason"] else "-", r["duplicate_final"]) for r in P))


if __name__ == "__main__":
    os.makedirs(RV, exist_ok=True)
    {"extra": step_extra, "list": step_list, "sheets": step_sheets, "final": step_final}[sys.argv[1]]()
