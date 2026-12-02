"""Inventory of external_raw: all_images.csv, sources_manifest.csv,
a quick within-source near-duplicate / flipped-copy check (pHash),
and one contact sheet of ~20 random images per source.
Read-only on the source folders."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, hashlib, json, os, random, re
from collections import Counter, defaultdict
import numpy as np
import imagehash
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = f"{EXTERNAL_RAW}"
FITZ_MAN = f"{FITZ_DIR}/hair_scalp/manifest.csv"
SHEETS = os.path.join(ROOT, "_contact_sheets")
os.makedirs(SHEETS, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def walk(d):
    for r, ds, fs in os.walk(d):
        ds[:] = sorted(x for x in ds if not x.startswith("."))
        for f in sorted(fs):
            if f.lower().endswith(IMG_EXT):
                yield os.path.join(r, f)


rows = []
# 1. Fitzpatrick17k confirmed
fitz = {r["md5hash"]: r for r in csv.DictReader(open(FITZ_MAN))}
for p in walk(os.path.join(ROOT, "confirmed")):
    m = hashlib.md5(open(p, "rb").read()).hexdigest()
    r = fitz.get(m, {})
    rows.append(dict(source="Fitzpatrick17k (confirmed)", file_path=p, folder_label=os.path.basename(os.path.dirname(p)),
                     original_label=r.get("fitzpatrick_label", ""), original_file_name=os.path.basename(p),
                     original_split="", md5=m,
                     notes=f"md5 in fitzpatrick manifest; url={r.get('original_url','')}; visual_label={r.get('visual_label','')}" if r else "md5 NOT in fitzpatrick manifest"))
# 2. Roboflow
RF = os.path.join(ROOT, "Head lice AI.v2i.clip")
for p in walk(RF):
    rel = os.path.relpath(p, RF).split(os.sep)
    fn = rel[-1]
    stem = re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", fn)
    orig = re.sub(r"_(jpg|jpeg|png|webp)$", r".\1", stem)
    rows.append(dict(source="Roboflow Head lice AI v2", file_path=p, folder_label=rel[1],
                     original_label="", original_file_name=orig, original_split=rel[0],
                     md5=hashlib.md5(open(p, "rb").read()).hexdigest(),
                     notes="class folder 'empty' = no class label in export; source-image stem=" + stem))
# 3. Mendeley
for p in walk(os.path.join(ROOT, "Pediculosis Capitis")):
    rows.append(dict(source="Mendeley 32 Curated Categories (Pediculosis Capitis)", file_path=p, folder_label="Pediculosis Capitis",
                     original_label="Pediculosis Capitis", original_file_name=os.path.basename(p), original_split="",
                     md5=hashlib.md5(open(p, "rb").read()).hexdigest(), notes=""))
# 4. GitHub Roy & Protity
GH = os.path.join(ROOT, "Scalp-Hair-Diseases-Detection")
for p in walk(GH):
    lab = os.path.relpath(p, GH).split(os.sep)[0]
    rows.append(dict(source="GitHub Roy & Protity", file_path=p, folder_label=lab, original_label=lab,
                     original_file_name=os.path.basename(p), original_split="",
                     md5=hashlib.md5(open(p, "rb").read()).hexdigest(), notes=""))
# 5. DermNet HF
for r in csv.DictReader(open(os.path.join(ROOT, "dermnet_hf/export_log.csv"))):
    if not r["file_path"]:
        continue
    rows.append(dict(source="DermNet (HF WahajRaza/Dermnet)", file_path=os.path.join(ROOT, r["file_path"]),
                     folder_label=r["label"], original_label=r["label"], original_file_name=r["original_file_name"],
                     original_split=r["split"], md5=r["md5"], notes=r["note"]))

# image size + pHash (plain and mirrored)
for r in rows:
    with Image.open(r["file_path"]) as im:
        r["width"], r["height"] = im.size
        g = ImageOps.exif_transpose(im).convert("RGB")
        r["_h"] = imagehash.phash(g).hash.flatten()
        r["_hm"] = imagehash.phash(ImageOps.mirror(g)).hash.flatten()
    r["file_path"] = os.path.relpath(r["file_path"], ROOT)

# quick within-source near-duplicate check
dup_stats = {}
for src in sorted({r["source"] for r in rows}):
    sub = [r for r in rows if r["source"] == src]
    H = np.packbits(np.array([r["_h"] for r in sub]), axis=1)
    HM = np.packbits(np.array([r["_hm"] for r in sub]), axis=1)
    def dist(A, B):
        x = np.bitwise_xor(A[:, None, :], B[None, :, :])
        return np.unpackbits(x, axis=2).sum(2)
    D, DM = dist(H, H), dist(H, HM)
    iu = np.triu_indices(len(sub), 1)
    same_md5 = sum(v - 1 for v in Counter(r["md5"] for r in sub).values() if v > 1)
    plain = D[iu] <= 4
    flip = (DM[iu] <= 4) & (D[iu] > 8)
    # images involved in any plain or flipped near-duplicate pair
    inv = set(iu[0][plain | flip]) | set(iu[1][plain | flip])
    for k, r in enumerate(sub):
        near = [j for j in range(len(sub)) if j != k and (D[k, j] <= 4 or DM[k, j] <= 4)]
        r["within_source_near_dups"] = len(near)
    dup_stats[src] = dict(n=len(sub), exact_md5_dups=int(same_md5), pairs_phash_le4=int(plain.sum()),
                          pairs_flipped_copy=int(flip.sum()), images_in_any_pair=len(inv))

cols = ["source", "file_path", "original_label", "original_file_name", "original_split",
        "folder_label", "md5", "width", "height", "within_source_near_dups", "notes"]
with open(os.path.join(ROOT, "all_images.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
json.dump(dup_stats, open(os.path.join(ROOT, "_scripts/within_source_dup_stats.json"), "w"), indent=1)
print(json.dumps(dup_stats, indent=1))

# Roboflow: augmentation families from file names
rf = [r for r in rows if r["source"].startswith("Roboflow")]
fam = Counter(re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", os.path.basename(r["file_path"])) for r in rf)
print("Roboflow source images:", len(fam), "family sizes:", Counter(fam.values()))
spl = defaultdict(set)
for r in rf:
    spl[re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", os.path.basename(r["file_path"]))].add(r["original_split"])
print("Roboflow families spanning >1 split:", sum(len(v) > 1 for v in spl.values()))
print("Roboflow split x family size:", Counter((min(v), fam[k]) for k, v in spl.items()))

# sizes summary
for src in sorted({r["source"] for r in rows}):
    s = Counter((r["width"], r["height"]) for r in rows if r["source"] == src)
    print(src, "top sizes:", s.most_common(4))

# contact sheets: 20 random images per source (DermNet: 4 per class)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()
rng = random.Random(42)
T = 230
for src in sorted({r["source"] for r in rows}):
    sub = [r for r in rows if r["source"] == src]
    if src.startswith("DermNet"):
        pick = []
        for c in sorted({r["original_label"] for r in sub}):
            pick += rng.sample([r for r in sub if r["original_label"] == c], 4)
    else:
        pick = rng.sample(sub, min(20, len(sub)))
    cols_n = 5
    sheet = Image.new("RGB", (cols_n * T, ((len(pick) + cols_n - 1) // cols_n) * (T + 34)), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(pick):
        im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, r["file_path"]))).convert("RGB")
        im.thumbnail((T - 6, T - 6))
        x, y = (i % cols_n) * T, (i // cols_n) * (T + 34)
        sheet.paste(im, (x + (T - im.width) // 2, y + 3))
        lab = r["folder_label"] if not src.startswith("DermNet") else r["original_label"].split()[0]
        d.text((x + 3, y + T - 1), f"{i+1}. {lab[:28]}", fill="black", font=font)
        d.text((x + 3, y + T + 14), r["original_file_name"][:32], fill="gray", font=font)
    name = re.sub(r"[^A-Za-z0-9]+", "_", src).strip("_") + ".jpg"
    sheet.save(os.path.join(SHEETS, name), quality=88)
    print("sheet", name, len(pick))
