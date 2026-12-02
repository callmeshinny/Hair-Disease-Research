"""Data-leakage illustration (2026-12-02): external originals next to their augmented copies found in the Kaggle data, with the
Kaggle split of each copy. Copies = pairs with duplicate_final=True in _dedup/pairs_final.csv (strict SIFT rule or visual review).
Writes OUT/leakage_examples.png (300 dpi) + leakage_examples_caption.txt (tmp + rename). Usage: python -I leakage_figure.py OUT_DIR"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import json, os, sys
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageOps
ROOT = f"{EXTERNAL_RAW}"; KD = f"{PROJECT_DIR}/data_processed/dataset_224_v3"
OUT = sys.argv[1]
PICK = [("dermnet_hf/Hair Loss Photos Alopecia and other Hair Diseases/alopecia-areata-74.jpg", "Alopecia Areata", "DermNet"),
        ("Scalp-Hair-Diseases-Detection/Psoriasis/3566__WatermarkedWyJXYXRlcm1hcmtlZCJd.jpg", "Psoriasis", "Roy & Protity (GitHub)"),
        ("Scalp-Hair-Diseases-Detection/Folliculitis/3664__WatermarkedWyJXYXRlcm1hcmtlZCJd.jpg", "Folliculitis", "Roy & Protity (GitHub)")]
PER = {"train": 3, "val": 2, "test": 2}
COL = {"train": "#1f4e9c", "val": "#b35c00", "test": "#b3001b"}
p = pd.read_csv(f"{ROOT}/_dedup/pairs_final.csv", dtype=str)
p = p[(p.kind == "EK") & (p.duplicate_final == "True")]
rows = []
for ext, cls, src in PICK:
    d = p[p.ext == ext].drop_duplicates("other").copy(); d["split"] = d.other.str.split("/").str[0]
    assert (d.other.str.split("/").str[1] == cls).all()
    cnt = d.split.value_counts().to_dict()
    sel = [r for s in ("train", "val", "test") for r in d[d.split == s].sort_values("other").other.tolist()[::max(1, cnt.get(s, 1) // PER[s])][:PER[s]]]
    rows.append((ext, cls, src, cnt, sel))
nc = 1 + sum(PER.values())
CW, IMG, GAP, LBL, TTL, LM, TOP = 1.25, 1.12, 0.22, 0.42, 0.26, 0.42, 0.45  # inches
W = LM + nc * CW + 0.25 * CW + 0.1; RH = TTL + IMG + LBL; H = TOP + len(rows) * RH + 0.1
fig = plt.figure(figsize=(W, H))
def ax_at(col, r):
    x = LM + col * CW + (0.25 * CW if col > 0 else 0); y = H - TOP - r * RH - TTL - IMG
    return fig.add_axes([x / W, y / H, IMG / W, IMG / H])
for r, (ext, cls, src, cnt, sel) in enumerate(rows):
    tot = sum(cnt.values()); ytop = H - TOP - r * RH
    fig.text(LM / W, (ytop - 0.08) / H, f"{cls}", fontsize=9, fontweight="bold", va="top")
    fig.text((LM + 1.25 * CW) / W, (ytop - 0.09) / H,
             f"{tot} augmented copies of this photo in the Kaggle data: {cnt.get('train', 0)} train / {cnt.get('val', 0)} val / "
             f"{cnt.get('test', 0)} test  (selection shown)", fontsize=7.5, va="top")
    ax = ax_at(0, r)
    ax.imshow(ImageOps.exif_transpose(Image.open(f"{ROOT}/{ext}")).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_edgecolor("black"); sp_.set_linewidth(2.5)
    ax.set_xlabel(f"EXTERNAL ORIGINAL\n{src}", fontsize=6.5, fontweight="bold", labelpad=3)
    for k, f in enumerate(sel):
        ax = ax_at(k + 1, r); sp = f.split("/")[0]
        ax.imshow(Image.open(f"{KD}/{f}").convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values(): sp_.set_edgecolor(COL[sp]); sp_.set_linewidth(2)
        ax.set_xlabel(f"Kaggle {sp.upper()}\n{os.path.splitext(os.path.basename(f))[0]}", fontsize=5.8, color=COL[sp], labelpad=3, fontweight="bold")
fig.text(0.5, 1 - 0.12 / H, "Data leakage in the Kaggle hair-disease dataset: one source photo, many augmented copies across train / val / test",
         fontsize=9.5, fontweight="bold", ha="center", va="top")
plt.savefig(f"{OUT}/leakage_examples.tmp.png", dpi=300); plt.close(fig)
os.replace(f"{OUT}/leakage_examples.tmp.png", f"{OUT}/leakage_examples.png")

og = json.load(open(f"{ROOT}/_dedup/kaggle_origin.json"))
lines = ["Figure: Data leakage in the Kaggle hair-disease dataset.",
         "Each row shows one photo from a public source (left, black frame) and a selection of its augmented copies "
         "(crops, flips, rotations, colour changes) found in the Kaggle dataset, labelled with the Kaggle split of each copy "
         "(train = blue, val = orange, test = red). "
         + " ".join(f"{cls}: {sum(cnt.values())} copies ({cnt.get('train', 0)} train / {cnt.get('val', 0)} val / {cnt.get('test', 0)} test)."
                    for _, cls, _, cnt, _ in rows),
         "Because copies of the same photo sit in both the training and the test split, the original test accuracy (88.82%) "
         "largely measures recognition of photos already seen in training.",
         "Key numbers: at least 93.7% of the Kaggle test images (1,643 of 1,753) have a near-duplicate (the same source photo) in "
         f"train or val. {og['Alopecia Areata']['matched']} Kaggle Alopecia Areata images trace back to only "
         f"{og['Alopecia Areata']['distinct_originals']} external originals; Folliculitis {og['Folliculitis']['matched']} images to "
         f"{og['Folliculitis']['distinct_originals']}; Psoriasis {og['Psoriasis']['matched']} to {og['Psoriasis']['distinct_originals']}.",
         "Method: perceptual hashing to find candidates, confirmed by SIFT + RANSAC (>= 8 inliers and NCC >= 0.6) or by visual review. "
         "Copy counts are lower bounds (only the nearest candidates were verified)."]
with open(f"{OUT}/leakage_examples_caption.txt.tmp", "w") as fh: fh.write("\n\n".join(lines) + "\n")
os.replace(f"{OUT}/leakage_examples_caption.txt.tmp", f"{OUT}/leakage_examples_caption.txt")
print("\n\n".join(lines))
