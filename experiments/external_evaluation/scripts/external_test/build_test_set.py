"""Parts 1C-1E: Kaggle origin table, external test set (copies), manifest, stage counts, contact sheets.
Resume-safe (2026-12-02; previous version kept as build_test_set_v1.py): every output is written to a temporary
name and renamed when complete; the test set is built in external_test.tmp/ and swapped in at the end.
Certainty of a kept image from a duplicate group = "certain" only if every member of the group is certain.
v3 (2026-12-02): duplicates come from _dedup/pairs_final.csv (strict rule md5 | SIFT n>=8 & NCC>=0.6, plus visual review
of weak pairs; column duplicate_final). The 10 Fitzpatrick 'pediculosis lids' images are certainty "pending_review":
counted separately, copied to _filtered/external_test_pending_review/ (not into external_test/), own contact sheet.
v4 (2026-12-02, user decision on the pending group; v3 kept as build_test_set_v3.py): FZ019, FZ020, FZ023 excluded
(papules on neck/nape, not lice); the other 7 move to Head Lice UNCERTAIN. Reasons in column user_decision of the manifest
(the 3 excluded images are listed there with in_test_set=no). No pending group any more."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, os, shutil, json, random, re, sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = f"{EXTERNAL_RAW}"
KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
OUT = f"{ROOT}/_filtered"; TEST = f"{OUT}/external_test"
ep = lambda f: f if f.startswith("/") else f"{ROOT}/{f}"
SHORT = {"DermNet (HF WahajRaza/Dermnet)": "DermNet", "Fitzpatrick17k (confirmed)": "Fitz", "Fitzpatrick17k (review, visual=scalp)": "Fitz",
         "GitHub Roy & Protity": "RoyProtity", "Mendeley 32 Curated Categories (Pediculosis Capitis)": "Mendeley", "Roboflow Head lice AI v2": "Roboflow"}
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness",
           "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]

z = np.load(f"{ROOT}/_dedup/distances_ext.npz"); EF, KF, S = list(z["ext_files"]), list(z["kaggle_files"]), z["EK_spec"]
h = np.load(f"{ROOT}/_dedup/hashes_external.npz"); SRC = dict(zip(EF, h["sources"])); MD5 = dict(zip(EF, h["md5"]))
lab = list(csv.DictReader(open(f"{OUT}/labelled.csv")))
L = {r["file_path"]: r for r in lab}
P = list(csv.DictReader(open(f"{ROOT}/_dedup/pairs_final.csv")))
for r in P: r["duplicate"] = r["duplicate_final"] == "True"; r["reason"] = r["final_reason"]
auto = np.zeros((0, 2), int)  # auto pairs are already in pairs_final.csv (verified + reviewed)
PENDING = "pending_review"
for c in lab:
    if c["source"].startswith("Fitzpatrick") and c["original_label"] == "pediculosis lids" and c["mapping_final"] == "certain":
        c["mapping_final"] = PENDING
USER_EXCL = {"FZ019", "FZ020", "FZ023"}
for c in lab:
    c["user_decision"] = ""
    if c["mapping_final"] == PENDING:
        if c["review_id"] in USER_EXCL:
            c["include_candidate"] = "no"; c["location"] = "neck/nape"
            c["user_decision"] = "EXCLUDED (user decision 2026-12-02, was pending_review): papules on the neck/nape, not lice"
        else:
            c["user_decision"] = ("pending_review -> UNCERTAIN (user decision 2026-12-02): Fitzpatrick label 'pediculosis lids' "
                                  "(lice of the eyelids) but the image shows scalp/hair")
        c["mapping_final"] = "uncertain"
CERTS = ("certain", "uncertain")
TESTP = f"{OUT}/external_test_pending_review"


def wtext(path, text):
    with open(path + ".tmp", "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def wcsv(path, rows_, cols=None):
    with open(path + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols or list(rows_[0]), extrasaction="ignore"); w.writeheader(); w.writerows(rows_)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def wjson(path, obj): wtext(path, json.dumps(obj, indent=1))


def wimg(im, path):
    tmp = path[:-4] + ".tmp.jpg"; im.save(tmp, quality=85); os.replace(tmp, path)

# ---- union-find over external duplicates
par = {f: f for f in EF}
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for r in P:
    if r["kind"] == "EE" and r["duplicate"]: par[find(r["ext"])] = find(r["other"])
group = {f: find(f) for f in EF}
gmembers = defaultdict(list)
for f in EF: gmembers[group[f]].append(f)

# ---- kaggle matches per external image
kmatch = defaultdict(list)  # ext -> [(kaggle file, reason, spec d)]
for r in P:
    if r["kind"] == "EK" and r["duplicate"]: kmatch[r["ext"]].append((r["other"], r["reason"], int(r["spec_d"])))
for i, j in auto:
    kmatch[EF[i]].append((KF[j], "same-class spec<=10", int(S[i, j])))
for f in kmatch: kmatch[f] = sorted(set(kmatch[f]), key=lambda x: x[2])
gk = defaultdict(set)  # group -> kaggle files
for f, m in kmatch.items(): gk[group[f]] |= {k for k, _, _ in m}

# ---- stages
rows = []
for c in lab:
    f = c["file_path"]; g = group[f]
    own = kmatch.get(f, [])
    grp_k = gk.get(g, set())
    c["kaggle_dup_own"] = "yes" if own else "no"
    c["kaggle_dup_via_group"] = "yes" if (not own and grp_k) else "no"
    c["kaggle_best_match"] = f"{own[0][0]} ({own[0][1]}, d={own[0][2]})" if own else (sorted(grp_k)[0] + " (via ext duplicate)" if grp_k else "")
    c["n_kaggle_matches"] = len(own)
    members = [x for x in gmembers[g] if x != f]
    c["ext_dup_group"] = g if members else ""
    c["ext_dup_members"] = "; ".join(f"{SHORT.get(SRC[x], SRC[x])}:{os.path.basename(x)}" for x in members[:6])
    if c["include_candidate"] != "yes":
        c["stage_note"] = f"excluded: location={c['location']}"
    elif own or grp_k:
        c["stage_note"] = "excluded: duplicate of Kaggle training data" + (" (via external duplicate)" if not own else "")
    rows.append(c)

# group-level selection among scalp, non-kaggle-dup images
pool = [c for c in rows if c["include_candidate"] == "yes" and c["kaggle_dup_own"] == "no" and c["kaggle_dup_via_group"] == "no"]
bygrp = defaultdict(list)
for c in pool: bygrp[group[c["file_path"]]].append(c)
final, conflicts = [], []
for g, cs in bygrp.items():
    classes = {c["mapped_class"] for c in cs}
    if len(classes) > 1:
        conflicts.append(cs)
        for c in cs: c["stage_note"] = "excluded: same photo labelled as different classes across sources: " + ", ".join(sorted(classes))
        continue
    cs.sort(key=lambda c: (-int(c["width"]) * int(c["height"]), c["source"]))
    keep = cs[0]
    keep["mapping_kept"] = (PENDING if any(c["mapping_final"] == PENDING for c in cs) else
                            "certain" if all(c["mapping_final"] == "certain" for c in cs) else "uncertain")
    keep["dedup_note"] = (f"kept (highest resolution) from duplicate group of {len(cs)}: " +
                          "; ".join(f"{SHORT[c['source']]}:{os.path.basename(c['file_path'])}" for c in cs[1:])) if len(cs) > 1 else ""
    for c in cs[1:]: c["stage_note"] = f"removed: cross-source/within-source duplicate of kept {SHORT[keep['source']]}:{os.path.basename(keep['file_path'])}"
    final.append(keep)

# ---- copy + manifest
TMP, TMPP = TEST + ".tmp", TESTP + ".tmp"
for t in (TMP, TMPP):
    if os.path.isdir(t): shutil.rmtree(t)  # leftover of an interrupted run of this script
man = []
for c in sorted(final, key=lambda c: (c["mapped_class"], c["source"], c["original_file_name"])):
    pend = c["mapping_kept"] == PENDING
    d = f"{TMPP if pend else TMP}/{c['mapped_class']}"; os.makedirs(d, exist_ok=True)
    src = ep(c["file_path"]); ext = os.path.splitext(src)[1].lower()
    name = f"{SHORT[c['source']]}__{c['md5'][:10]}{ext}"
    shutil.copy2(src, f"{d}/{name}")
    man.append(dict(file=f"_filtered/{'external_test_pending_review' if pend else 'external_test'}/{c['mapped_class']}/{name}", source=c["source"], source_path=c["file_path"],
                    original_file_name=c["original_file_name"], original_label=c["original_label"], original_split=c["original_split"],
                    md5=c["md5"], width=c["width"], height=c["height"], mapped_class=c["mapped_class"], certainty=c["mapping_kept"],
                    mapping_rule=c["rule"], location=c["location"], borderline=c["borderline"], closeup=c["closeup"],
                    location_note=c["location_note"], kaggle_duplicate="no",
                    nearest_kaggle_spec_d=int(S[EF.index(c["file_path"])].min()),
                    duplicate_info=c.get("dedup_note", "") or "no duplicate found in other external images",
                    user_decision=c["user_decision"], in_test_set="yes"))
n_copied = sum(len(fs) for t in (TMP, TMPP) for _, _, fs in os.walk(t))
assert n_copied == len(man), (n_copied, len(man))
for t, dst in ((TMP, TEST), (TMPP, TESTP)):
    if os.path.isdir(dst): os.replace(dst, dst + ".old")
    if os.path.isdir(t): os.replace(t, dst)
    if os.path.isdir(dst + ".old"): shutil.rmtree(dst + ".old")
man_out = man + [dict(file="", source=c["source"], source_path=c["file_path"], original_file_name=c["original_file_name"],
                      original_label=c["original_label"], original_split=c["original_split"], md5=c["md5"], width=c["width"],
                      height=c["height"], mapped_class=c["mapped_class"], certainty="excluded", mapping_rule=c["rule"],
                      location=c["location"], borderline=c["borderline"], closeup=c["closeup"], location_note=c["location_note"],
                      kaggle_duplicate="", nearest_kaggle_spec_d="", duplicate_info="", user_decision=c["user_decision"], in_test_set="no")
                 for c in sorted(lab, key=lambda c: c["review_id"]) if c["review_id"] in USER_EXCL]
wcsv(f"{OUT}/external_test_manifest.csv", man_out)
# full per-candidate audit
cols = ["review_id", "source", "file_path", "original_file_name", "mapped_class", "mapping_final", "location", "borderline", "closeup",
        "include_candidate", "kaggle_dup_own", "kaggle_dup_via_group", "n_kaggle_matches", "kaggle_best_match", "ext_dup_members", "stage_note"]
for c in final: c["stage_note"] = "IN TEST SET (" + c["mapping_kept"] + ")"
wcsv(f"{OUT}/candidates_audit.csv", rows, cols + ["mapping_kept"])

# ---- stage table (unique images per class x source), certain and uncertain separately
def key(c): return (c["mapped_class"], SHORT[c["source"]])
uniq = {}
for c in rows: uniq.setdefault(c["file_path"], c)
STAGES = ["mapped", "on scalp", "not a Kaggle dup", "after cross-source dedup"]
st = {cert: defaultdict(lambda: [0] * 4) for cert in CERTS}
for c in uniq.values():
    t = st[c["mapping_final"]][key(c)]; t[0] += 1
    if c["include_candidate"] == "yes":
        t[1] += 1
        if c["kaggle_dup_own"] == "no" and c["kaggle_dup_via_group"] == "no": t[2] += 1
for c in final: st[c["mapping_kept"]][key(c)][3] += 1
lines = ["Stages: mapped -> on scalp -> not a Kaggle duplicate -> after cross-source dedup (one image per duplicate group).",
         "Stages 1-3 use each image's own certainty; the last stage uses the kept image's group certainty "
         "(certain only if all duplicates are certain). The 10 Fitzpatrick 'pediculosis lids' images (formerly pending_review): "
         "3 excluded at 'on scalp' (neck/nape papules, user decision), 7 counted as UNCERTAIN Head Lice.", ""]
for cert in CERTS:
    lines += [f"### {cert.upper()}" + (" (main result)" if cert == "certain" else ""), "",
              "| Class | Source | " + " | ".join(STAGES) + " |", "|---|---|" + "---|" * 4]
    tot = [0] * 4
    for k in sorted(st[cert]):
        v = st[cert][k]; tot = [x + y for x, y in zip(tot, v)]
        lines.append(f"| {k[0]} | {k[1]} | " + " | ".join(map(str, v)) + " |")
    lines += ["| **All** | | " + " | ".join(f"**{x}**" for x in tot) + " |", ""]
lines += ["### Per class (certain / uncertain)", "", "| Class | " + " | ".join(STAGES) + " |", "|---|" + "---|" * 4]
for cl_ in CLASSES + ["**All**"]:
    vv = [[sum(v[i] for k, v in st[ce].items() if cl_ == "**All**" or k[0] == cl_) for i in range(4)] for ce in CERTS]
    lines.append(f"| {cl_} | " + " | ".join(" / ".join(str(vv[j][i]) for j in range(len(CERTS))) for i in range(4)) + " |")
conf_txt = [[(SHORT[c['source']], c['mapped_class'], os.path.basename(c['file_path'])) for c in cs] for cs in conflicts]
lines += ["", f"Duplicate groups excluded because sources disagree on the class: {len(conflicts)}"] + [f"- {x}" for x in conf_txt]
wtext(f"{OUT}/stage_counts.md", "\n".join(lines) + "\n")
print("\n".join(lines))
print("label conflicts:", [[(SHORT[c['source']], c['mapped_class'], os.path.basename(c['file_path'])) for c in cs] for cs in conflicts])

# ---- Part C: Kaggle origin table
kc = Counter(f.split("/")[1] for f in KF)
k2ext = defaultdict(set)
for f, m in kmatch.items():
    for k, _, _ in m: k2ext[k].add(f)
orig_lines = ["| Kaggle class | Kaggle images (train+val+test) | matched to an external image | % | distinct external originals | matched by source of original |", "|---|---|---|---|---|---|"]
origin_json = {}
for c in CLASSES:
    ks = [k for k in KF if k.split("/")[1] == c]
    matched = [k for k in ks if k2ext.get(k)]
    groups = {group[e] for k in matched for e in k2ext[k]}
    bysrc = Counter()
    for k in matched:
        srcs = {SHORT.get(SRC[e], SRC[e]) for e in k2ext[k]}
        bysrc[" + ".join(sorted(srcs))] += 1
    origin_json[c] = dict(n=len(ks), matched=len(matched), distinct_originals=len(groups), by_source=dict(bysrc))
    orig_lines.append(f"| {c} | {len(ks)} | {len(matched)} | {100*len(matched)/len(ks):.1f}% | {len(groups)} | " +
                      ", ".join(f"{s} {n}" for s, n in bysrc.most_common()) + " |")
allm = [k for k in KF if k2ext.get(k)]
orig_lines.append(f"| **All** | {len(KF)} | {len(allm)} | {100*len(allm)/len(KF):.1f}% | {len({group[e] for k in allm for e in k2ext[k]})} | |")
wtext(f"{ROOT}/_dedup/kaggle_origin_table.md", "\n".join(orig_lines) + "\n")
wjson(f"{ROOT}/_dedup/kaggle_origin.json", origin_json)
print("\n".join(orig_lines))

# Roboflow overlap
rf = [f for f in EF if SRC[f].startswith("Roboflow")]
fam = lambda f: re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", os.path.basename(f))
rfm = {fam(f) for f in rf if kmatch.get(f)}
allfam = {fam(f) for f in rf}
kstyle = {x for x in allfam if re.match(r"^(seborrheic_dermatitis|head_lice)_\d+", x)}
print(f"Roboflow: {len(rfm)}/{len(allfam)} source images have a verified Kaggle duplicate; Kaggle-style names: {len(rfm & kstyle)}/{len(kstyle)}; other names: {len(rfm - kstyle)}/{len(allfam - kstyle)}")
rk = Counter(k.split('/')[1] for f in rf for k, _, _ in kmatch.get(f, []))
print("Roboflow-matched Kaggle classes:", dict(rk))
wjson(f"{ROOT}/_dedup/roboflow_overlap.json", dict(roboflow_sources_matched=len(rfm), roboflow_sources=len(allfam), kaggle_style_matched=len(rfm & kstyle),
               kaggle_style=len(kstyle), other_matched=len(rfm - kstyle), kaggle_classes=dict(rk)))

# ---- contact sheets
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
def tile(p, T):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((T - 4, T - 4)); return im
os.makedirs(f"{OUT}/contact_sheets", exist_ok=True)
for c in CLASSES:
    for cert in ("certain", "uncertain"):
        items = [m for m in man if m["mapped_class"] == c and m["certainty"] == cert]
        if not items: continue
        T, NC = 200, 6
        for s in range(0, len(items), 48):
            chunk = items[s:s + 48]
            sheet = Image.new("RGB", (NC * T, ((len(chunk) + NC - 1) // NC) * (T + 32) + 26), "white"); d = ImageDraw.Draw(sheet)
            d.text((4, 4), f"{c} - {cert} - {len(items)} images" + (f" (part {s//48+1})" if len(items) > 48 else ""), fill="black", font=font)
            for i, m in enumerate(chunk):
                im = tile(f"{ROOT}/{m['file']}", T); x, y = (i % NC) * T, 26 + (i // NC) * (T + 32)
                sheet.paste(im, (x + (T - im.width) // 2, y + 2))
                d.text((x + 3, y + T - 2), f"{m['md5'][:8]} {SHORT[m['source']]}", fill="black", font=font)
                d.text((x + 3, y + T + 12), f"{m['certainty']}{' B' if m['borderline']=='yes' else ''}{' closeup' if m['closeup']=='yes' else ''}", fill="gray", font=font)
            sfx = f"_part{s//48+1}" if len(items) > 48 else ""
            wimg(sheet, f"{OUT}/contact_sheets/{c.replace(' ', '_')}_{cert}{sfx}.jpg")

# pending_review sheet: all Fitzpatrick 'pediculosis lids' images with their stage outcome
pend_rows = [c for c in rows if c["user_decision"]]
T, NC = 220, 5
sheet = Image.new("RGB", (NC * T, ((len(pend_rows) + NC - 1) // NC) * (T + 46) + 26), "white"); d = ImageDraw.Draw(sheet)
d.text((4, 4), f"Former PENDING REVIEW - Fitzpatrick 'pediculosis lids' - user decision 2026-12-02 - {len(pend_rows)} images", fill="black", font=font)
for i, c in enumerate(sorted(pend_rows, key=lambda c: c["review_id"])):
    im = tile(ep(c["file_path"]), T); x, y = (i % NC) * T, 26 + (i // NC) * (T + 46)
    sheet.paste(im, (x + (T - im.width) // 2, y + 2))
    d.text((x + 3, y + T - 2), f"{c['md5'][:8]} Fitz {c['review_id']}", fill="black", font=font)
    st_ = c.get("stage_note", "")
    d.text((x + 3, y + T + 12), ("-> UNCERTAIN, in test set" if st_.startswith("IN TEST") else "EXCLUDED: neck/nape papules" if c["review_id"] in USER_EXCL else st_)[:30], fill="gray", font=font)
    d.text((x + 3, y + T + 26), f"{c['width']}x{c['height']}", fill="gray", font=font)
wimg(sheet, f"{OUT}/contact_sheets/Head_Lice_former_pending_decisions.jpg")

# Kaggle origin examples: external originals with the most Kaggle copies, one per class where possible
ex = sorted(((len(m), f) for f, m in kmatch.items() if not SRC[f].startswith("Roboflow")), reverse=True)
picked, seen_cls = [], set()
for n, f in ex:
    kcl = Counter(k.split("/")[1] for k, _, _ in kmatch[f]).most_common(1)[0][0]
    if kcl in seen_cls: continue
    seen_cls.add(kcl); picked.append(f)
    if len(picked) >= 8: break
T = 170; NCOL = 7
sheet = Image.new("RGB", (NCOL * T, len(picked) * (T + 30)), "white"); d = ImageDraw.Draw(sheet)
for r_, f in enumerate(picked):
    y = r_ * (T + 30)
    sheet.paste(tile(ep(f), T), (2, y + 2)); d.rectangle([0, y, T - 1, y + T - 1], outline="red", width=3)
    d.text((3, y + T), f"EXTERNAL {SHORT[SRC[f]]}: {os.path.basename(f)[:20]}", fill="red", font=font)
    for k_, (k, why, dd) in enumerate(kmatch[f][:NCOL - 1]):
        x = (k_ + 1) * T; sheet.paste(tile(f"{KD}/{k}", T), (x + 2, y + 2))
        d.text((x + 3, y + T), f"{k.split('/')[0]} {os.path.basename(k)[:18]}", fill="black", font=font)
        d.text((x + 3, y + T + 13), f"{why[:12]} d={dd}", fill="gray", font=font)
wimg(sheet, f"{ROOT}/_dedup/kaggle_origin_examples.jpg")
print("final", len(man), "pending", sum(m["certainty"] == PENDING for m in man), Counter((m["mapped_class"], m["certainty"]) for m in man))
