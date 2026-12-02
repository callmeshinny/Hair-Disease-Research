"""Internal Kaggle duplicate audit - re-check with SIFT (2026-12-02). Resume-safe; earlier audit files are only read.
Strict rule: duplicate = identical md5 OR (SIFT+RANSAC inliers >= 8 AND warped NCC >= 0.6)  (verify2 from external_raw/_scripts).
Steps (each skips work already on disk; outputs via tmp + rename):
  sheets   recover the exact pairs on the earlier 'likely_examples_*' and 'borderline_examples_d10' sheets by matching each
           tile back to the dataset images -> sheet_pairs.csv
  pairs    pairs to verify -> pairs_to_verify.csv : per test image its 5 nearest train/val images (any class, min-over-crops
           pHash d<=12), its best same-class match (any d), the 17 earlier cross-class candidates, and all sheet pairs
  verify   SIFT on all pairs, appended per chunk -> verify_progress.csv
  sample   random sample of pairs counted as duplicates before (tier 'likely') whose test image fails the strict rule
           -> review/sample_pairs.csv + review sheets; decisions by eye go to review/decisions.csv
  report   per-class table, sheet agreement, clean-test metrics, old vs new -> recheck_report.md, test_strict_audit.csv,
           clean_test_metrics_strict.json
Usage: python -I recheck.py sheets|pairs|verify|sample|report"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, glob, hashlib, json, os, random, sys, time
from collections import Counter, defaultdict

AUD = f"{FITZ_DIR}/duplicate_audit"
OUT = f"{AUD}/recheck_sift"
DATA = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
RES = f"{PROJECT_DIR}/results"
SCRIPTS = f"{EXT_SCRIPTS}"
RUNS = {"VGG16": "vgg16_seed42_20261107_211549", "InceptionV3": "inceptionv3_seed42_20261023_161640",
        "DenseNet169": "densenet169_seed42_20261023_165946", "MobileNetV2": "mobilenetv2_seed42_20261021_042340"}
CHUNK = 300


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(f"{OUT}/recheck.log", "a") as fh: fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())


def wcsv(path, rows, cols=None):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols or list(rows[0]), extrasaction="ignore"); w.writeheader(); w.writerows(rows)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def wtext(path, text):
    with open(path + ".tmp", "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def strict(n, ncc, md5same=False):
    if md5same: return True
    try: return int(n) >= 8 and float(ncc) >= 0.6
    except (TypeError, ValueError): return False


def load_dist():
    import numpy as np
    z = np.load(f"{AUD}/distances.npz")
    return z["D"], [str(x) for x in z["test"]], [str(x) for x in z["trainval"]]


# ---------------------------------------------------------------- sheets
def step_sheets():
    import numpy as np, cv2
    from PIL import Image
    D, T, V = load_dist()
    allf = T + V
    def desc(a):
        g = cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel(); g -= g.mean(); return g / (np.linalg.norm(g) + 1e-6)
    cache = f"{OUT}/_tile_desc.npy"
    if os.path.exists(cache): DS = np.load(cache)
    else:
        DS = np.stack([desc(np.asarray(Image.open(f"{DATA}/{f}").convert("L"))) for f in allf])
        with open(cache + ".tmp", "wb") as fh: np.save(fh, DS)
        os.replace(cache + ".tmp", cache)
    isT = np.array([True] * len(T) + [False] * len(V))
    rows = []
    sheets = sorted(glob.glob(f"{AUD}/contact_sheets/likely_examples_*.jpg")) + [f"{AUD}/contact_sheets/borderline_examples_d10.jpg"]
    for sp in sheets:
        g = np.asarray(Image.open(sp).convert("L"))
        # fixed grid measured from the sheets: 3 pairs per row, tiles 140x140 at x=0/144, 300/444, 600/744; y = 26 + 170*k
        pairs = []
        for ry in range(26, g.shape[0] - 139, 170):
            for cx in (0, 300, 600):
                a, b = (cx, ry, 140, 140), (cx + 144, ry, 140, 140)
                if (g[ry:ry + 140, cx:cx + 140] < 240).mean() < 0.2: continue  # empty cell
                pairs.append((a, b))
        for pi, (a, b) in enumerate(pairs, 1):
            res = []
            for bx, want_test in ((a, True), (b, False)):
                x, y, w, h = bx; d = desc(g[y:y + h, x:x + w])
                sc = DS @ d; sc[isT != want_test] = -9
                j = int(sc.argmax()); res.append((allf[j], float(sc[j])))
            tier = "borderline_d10" if "borderline" in sp else "likely"
            rows.append(dict(sheet=os.path.basename(sp), pos=pi, tier=tier, test=res[0][0], match=res[1][0],
                             test_corr=round(res[0][1], 3), match_corr=round(res[1][1], 3)))
        log(f"{os.path.basename(sp)}: {len(pairs)} pairs")
    wcsv(f"{OUT}/sheet_pairs.csv", rows)
    aud = {r["test_file"]: r for r in csv.DictReader(open(f"{AUD}/test_duplicate_audit.csv"))}
    agree = sum(aud[r["test"]]["best_same_class_match"] == r["match"] for r in rows)
    log(f"sheet pairs {len(rows)}; low-confidence tiles (corr<0.9): {sum(min(r['test_corr'], r['match_corr']) < 0.9 for r in rows)}; "
        f"match == audit best_same_class_match: {agree}")


# ---------------------------------------------------------------- pairs
def step_pairs():
    import numpy as np
    D, T, V = load_dist()
    tc = np.array([f.split("/")[1] for f in T]); vc = np.array([f.split("/")[1] for f in V])
    Vi = {f: j for j, f in enumerate(V)}; Ti = {f: i for i, f in enumerate(T)}
    P = {}
    def add(i, j, why):
        k = (T[i], V[j]); P.setdefault(k, set()).add(why)
    for i in range(len(T)):
        order = np.argsort(D[i], kind="stable")
        for j in order[:5]:
            if D[i, j] <= 12: add(i, j, "top5")
        same = np.where(vc == tc[i])[0]; j = same[np.argmin(D[i, same])]; add(i, j, "best_same_class")
    for l in open(f"{AUD}/cross_class_candidates.txt"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 4: add(Ti[p[2]], Vi[p[3]], "cross_class_candidate_" + p[0])
    if os.path.exists(f"{OUT}/sheet_pairs.csv"):
        for r in csv.DictReader(open(f"{OUT}/sheet_pairs.csv")): add(Ti[r["test"]], Vi[r["match"]], "sheet_" + r["tier"])
    rows = [dict(test=t, other=v, d=int(D[Ti[t], Vi[v]]), why=";".join(sorted(w))) for (t, v), w in sorted(P.items())]
    wcsv(f"{OUT}/pairs_to_verify.csv", rows)
    log(f"pairs to verify: {len(rows)} " + str(Counter(w for r in rows for w in r['why'].split(';') if not w.startswith('cross'))))


# ---------------------------------------------------------------- verify
def work(chunk):
    if SCRIPTS not in sys.path: sys.path.insert(0, SCRIPTS)
    from sift_verify import verify2
    out = []
    for t, v in chunk:
        try: n, ncc, fl = verify2(f"{DATA}/{t}", f"{DATA}/{v}")
        except Exception: n, ncc, fl = -1, -1.0, False
        out.append((t, v, n, round(ncc, 4), fl))
    return out


def read_progress():
    p = f"{OUT}/verify_progress.csv"; done = {}
    if not os.path.exists(p): return done
    raw = open(p, "rb").read()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        with open(p + ".tmp", "wb") as fh: fh.write(raw); fh.flush(); os.fsync(fh.fileno())
        os.replace(p + ".tmp", p); log("progress: dropped truncated last line")
    for r in csv.reader(raw.decode().splitlines()[1:]):
        if len(r) == 5: done[(r[0], r[1])] = (int(r[2]), float(r[3]), r[4] == "True")
    return done


def step_verify():
    from multiprocessing import Pool
    pairs = [(r["test"], r["other"]) for r in csv.DictReader(open(f"{OUT}/pairs_to_verify.csv"))]
    done = read_progress(); todo = [p for p in pairs if p not in done]
    log(f"verify: total {len(pairs)}, done {len(pairs) - len(todo)}, todo {len(todo)}")
    if not todo: return
    p = f"{OUT}/verify_progress.csv"; new = not os.path.exists(p)
    fh = open(p, "a", newline=""); w = csv.writer(fh)
    if new: w.writerow(["test", "other", "n", "ncc", "flip"]); fh.flush()
    chunks = [todo[s:s + CHUNK] for s in range(0, len(todo), CHUNK)]
    t0 = time.time(); nd = 0
    with Pool(8) as pool:
        for ci, res in enumerate(pool.imap_unordered(work, chunks, chunksize=1), 1):
            w.writerows(res); fh.flush(); os.fsync(fh.fileno()); nd += len(res)
            el = time.time() - t0
            log(f"chunk {ci}/{len(chunks)} {nd}/{len(todo)} {nd / el:.1f} pairs/s ETA {(len(todo) - nd) / (nd / el) / 60:.1f} min")
    fh.close(); log("verify done")


# ---------------------------------------------------------------- per-image status
def md5s(files):
    p = f"{OUT}/md5.csv"; have = {}
    if os.path.exists(p): have = {r["file"]: r["md5"] for r in csv.DictReader(open(p))}
    miss = [f for f in files if f not in have]
    if miss:
        for f in miss: have[f] = hashlib.md5(open(f"{DATA}/{f}", "rb").read()).hexdigest()
        wcsv(p, [dict(file=f, md5=m) for f, m in sorted(have.items())])
    return have


def status():
    D, T, V = load_dist()
    M = md5s(T + V)
    vm = defaultdict(list)
    for f in V: vm[M[f]].append(f)
    res = read_progress()
    pairs = list(csv.DictReader(open(f"{OUT}/pairs_to_verify.csv")))
    per = {t: dict(md5_match="", strict_match="", best_n=-1, best_ncc=-1.0, n_pairs=0) for t in T}
    for t in T:
        if vm.get(M[t]): per[t]["md5_match"] = vm[M[t]][0]
    for r in pairs:
        n, ncc, fl = res[(r["test"], r["other"])]; s = per[r["test"]]; s["n_pairs"] += 1
        if strict(n, ncc) and not s["strict_match"]: s["strict_match"] = r["other"]
        if (ncc, n) > (s["best_ncc"], s["best_n"]): s["best_n"], s["best_ncc"] = n, ncc
    for t, s in per.items(): s["strict_dup"] = bool(s["md5_match"] or s["strict_match"])
    return per, res, pairs


# ---------------------------------------------------------------- sample
def step_sample():
    from PIL import Image, ImageDraw, ImageFont
    per, res, pairs = status()
    aud = {r["test_file"]: r for r in csv.DictReader(open(f"{AUD}/test_duplicate_audit.csv"))}
    p = f"{OUT}/review/sample_pairs.csv"
    os.makedirs(f"{OUT}/review/sheets", exist_ok=True)
    if not os.path.exists(p):
        fail = sorted(t for t, r in aud.items() if r["tier"] == "likely" and not per[t]["strict_dup"])
        rng = random.Random(20261202); rng.shuffle(fail)
        rows = []
        for k, t in enumerate(fail, 1):
            o = aud[t]["best_same_class_match"] if aud[t]["cross_class_confirmed"] != "True" else aud[t]["best_cross_class_match"]
            n, ncc, _ = res.get((t, o), (-9, -9, False))
            rows.append(dict(sample_id=f"S{k:04d}", test=t, other=o, d=aud[t]["min_same_class_dist"], n=n, ncc=ncc))
        wcsv(p, rows); log(f"likely-but-failing-strict test images: {len(rows)} (sample list written in random order)")
    rows = list(csv.DictReader(open(p)))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12); T_ = 180
    upto = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    for s in range(0, min(upto, len(rows)), 16):
        out = f"{OUT}/review/sheets/sample_{s // 16 + 1:02d}.jpg"
        if os.path.exists(out): continue
        ch = rows[s:s + 16]
        im = Image.new("RGB", (4 * T_ + 8, ((len(ch) + 1) // 2) * (T_ + 18) + 4), "white"); d = ImageDraw.Draw(im)
        for i, r in enumerate(ch):
            x = (i % 2) * (2 * T_ + 8); y = (i // 2) * (T_ + 18)
            for k, f in enumerate((r["test"], r["other"])):
                t = Image.open(f"{DATA}/{f}").convert("RGB"); t.thumbnail((T_ - 4, T_ - 4)); im.paste(t, (x + k * T_ + 2, y + 2))
            d.rectangle([x, y, x + 2 * T_ - 1, y + T_ - 1], outline="black")
            d.text((x + 3, y + T_), f"{r['sample_id']} d={r['d']} n={r['n']} ncc={float(r['ncc']):.2f} {r['test'].split('/')[1][:12]}", fill="black", font=font)
        tmp = out[:-4] + ".tmp.jpg"; im.save(tmp, quality=88); os.replace(tmp, out)
    log(f"sample sheets: {sorted(os.listdir(f'{OUT}/review/sheets'))}")


# ---------------------------------------------------------------- precision check of the strict rule
def step_precision():
    """Random 48 test images that PASS the strict rule, shown with their strict match -> review/precision_pairs.csv,
    sheets review/sheets/precision_NN.jpg; decisions by eye in review/precision_decisions.csv."""
    from PIL import Image, ImageDraw, ImageFont
    per, res, pairs = status()
    p = f"{OUT}/review/precision_pairs.csv"
    if not os.path.exists(p):
        ok = sorted(t for t, s in per.items() if s["strict_match"])
        rng = random.Random(7); rng.shuffle(ok)
        rows = []
        for k, t in enumerate(ok[:48], 1):
            o = per[t]["strict_match"]; n, ncc, _ = res[(t, o)]
            rows.append(dict(precision_id=f"Q{k:03d}", test=t, other=o, n=n, ncc=ncc))
        wcsv(p, rows)
    rows = list(csv.DictReader(open(p)))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12); T_ = 180
    for s in range(0, len(rows), 16):
        out = f"{OUT}/review/sheets/precision_{s // 16 + 1:02d}.jpg"
        if os.path.exists(out): continue
        ch = rows[s:s + 16]
        im = Image.new("RGB", (4 * T_ + 8, ((len(ch) + 1) // 2) * (T_ + 18) + 4), "white"); d = ImageDraw.Draw(im)
        for i, r in enumerate(ch):
            x = (i % 2) * (2 * T_ + 8); y = (i // 2) * (T_ + 18)
            for k, f in enumerate((r["test"], r["other"])):
                t = Image.open(f"{DATA}/{f}").convert("RGB"); t.thumbnail((T_ - 4, T_ - 4)); im.paste(t, (x + k * T_ + 2, y + 2))
            d.rectangle([x, y, x + 2 * T_ - 1, y + T_ - 1], outline="black")
            d.text((x + 3, y + T_), f"{r['precision_id']} n={r['n']} ncc={float(r['ncc']):.2f} {r['test'].split('/')[1][:10]}>{r['other'].split('/')[1][:10]}", fill="black", font=font)
        tmp = out[:-4] + ".tmp.jpg"; im.save(tmp, quality=88); os.replace(tmp, out)
    log("precision sheets written")


# ---------------------------------------------------------------- report
def metrics(y, p):
    import numpy as np
    y, p = np.array(y), np.array(p); labels = sorted(set(y) | set(p)); f1 = []
    for c in labels:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(y == p)), float(np.mean(f1)), int((y != p).sum())


def step_report():
    per, res, pairs = status()
    aud = {r["test_file"]: r for r in csv.DictReader(open(f"{AUD}/test_duplicate_audit.csv"))}
    dec = {r["sample_id"]: r for r in csv.DictReader(open(f"{OUT}/review/decisions.csv"))} if os.path.exists(f"{OUT}/review/decisions.csv") else {}
    samp = list(csv.DictReader(open(f"{OUT}/review/sample_pairs.csv")))
    rev = [s for s in samp if s["sample_id"] in dec]
    n_same = sum(dec[s["sample_id"]]["decision"] == "same" for s in rev)
    rate = n_same / len(rev) if rev else float("nan")
    rows = []
    for t in sorted(per):
        a = aud[t]; s = per[t]
        rows.append(dict(test_file=t, cls=t.split("/")[1], old_tier=a["tier"], old_likely=a["tier"] == "likely",
                         md5_match=s["md5_match"], strict_sift_match=s["strict_match"], strict_dup=s["strict_dup"],
                         best_inliers=s["best_n"], best_ncc=round(s["best_ncc"], 3), n_pairs_checked=s["n_pairs"],
                         visual_review=dec[next(x["sample_id"] for x in samp if x["test"] == t)]["decision"] if any(x["test"] == t and x["sample_id"] in dec for x in samp) else ""))
    wcsv(f"{OUT}/test_strict_audit.csv", rows)
    cls = sorted({r["cls"] for r in rows})
    L = ["# Internal Kaggle duplicate audit - SIFT re-check (2026-12-02)", "",
         "Strict rule: identical md5, or SIFT+RANSAC >= 8 inliers AND warped NCC >= 0.6. Pairs checked per test image: its 5 nearest "
         "train/val images by the earlier min-over-crops pHash (d<=12, any class) + its best same-class match + earlier cross-class candidates.", "",
         f"Visual review of pairs counted as duplicates before but failing the strict rule: {len(rev)} reviewed, {n_same} same photo "
         f"({100 * rate:.0f}%).", "",
         ("Precision check of the strict rule: " + (lambda q: f"{sum(r['decision'] == 'same' for r in q)}/{len(q)} randomly sampled strict matches are the same photo by eye.")(list(csv.DictReader(open(f"{OUT}/review/precision_decisions.csv")))) if os.path.exists(f"{OUT}/review/precision_decisions.csv") else ""), "",
         "## Per class", "", "| Class | test n | OLD likely dup (d<=8 + cross) | % | NEW strict dup | % | old-likely that fail strict | est. real dup (strict + reviewed rate x failing) | % |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in cls + ["ALL"]:
        rr = [r for r in rows if c == "ALL" or r["cls"] == c]; n = len(rr)
        ol = sum(r["old_likely"] for r in rr); ns = sum(r["strict_dup"] for r in rr)
        fl = sum(r["old_likely"] and not r["strict_dup"] for r in rr); est = ns + rate * fl
        b = "**" if c == "ALL" else ""
        L.append(f"| {b}{c}{b} | {n} | {ol} | {100 * ol / n:.1f}% | {ns} | {100 * ns / n:.1f}% | {fl} | {est:.0f} | {100 * est / n:.1f}% |")
    # strict dups that were not 'likely' before
    extra = Counter(r["old_tier"] for r in rows if r["strict_dup"] and not r["old_likely"])
    L += ["", f"Strict duplicates among test images NOT counted as likely before: {sum(extra.values())} (by old tier: {dict(extra)})"]
    # sheet agreement
    sp = list(csv.DictReader(open(f"{OUT}/sheet_pairs.csv")))
    L += ["", "## Your earlier visual confirmation (exact pairs on the 'likely' and 'borderline d=10' sheets)", "",
          "| Sheet tier | pairs | pass strict rule | fail | failing pairs (inliers / NCC) |", "|---|---|---|---|---|"]
    for tier in ("likely", "borderline_d10"):
        ps = [r for r in sp if r["tier"] == tier]
        ok = []; bad = []
        for r in ps:
            n, ncc, _ = res[(r["test"], r["match"])]
            m = md5s([r["test"], r["match"]]); md = m[r["test"]] == m[r["match"]]
            (ok if strict(n, ncc, md) else bad).append((r, n, ncc))
        L.append(f"| {tier} | {len(ps)} | {len(ok)} | {len(bad)} | " + "; ".join(f"{os.path.basename(r['test'])}~{os.path.basename(r['match'])} ({n}/{ncc:.2f})" for r, n, ncc in bad) + " |")
    # metrics
    import numpy as np
    sub = {"full test": lambda r: True, "clean OLD (drop likely)": lambda r: not r["old_likely"],
           "clean NEW strict (drop strict dups)": lambda r: not r["strict_dup"],
           "clean NEW strict + reviewed (drop strict dups and reviewed-same)": lambda r: not r["strict_dup"] and r["visual_review"] != "same",
           "strict duplicates only": lambda r: r["strict_dup"]}
    R = {r["test_file"]: r for r in rows}
    out = {}
    L += ["", "## Clean-test metrics", "", "| Model | subset | n | accuracy | macro-F1 | errors |", "|---|---|---|---|---|---|"]
    for name, run in RUNS.items():
        P = list(csv.DictReader(open(f"{RES}/{run}/test_predictions.csv")))
        for sn, keep in sub.items():
            sel = [p for p in P if keep(R[p["file"]])]
            a, f, e = metrics([p["true"] for p in sel], [p["pred"] for p in sel])
            out[f"{name} | {sn}"] = dict(n=len(sel), accuracy=a, macro_f1=f, errors=e)
            L.append(f"| {name} | {sn} | {len(sel)} | {100 * a:.2f}% | {100 * f:.2f}% | {e} |")
    wtext(f"{OUT}/clean_test_metrics_strict.json", json.dumps(out, indent=1))
    wtext(f"{OUT}/recheck_report.md", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"sheets": step_sheets, "pairs": step_pairs, "verify": step_verify, "sample": step_sample, "precision": step_precision, "report": step_report}[sys.argv[1]]()
