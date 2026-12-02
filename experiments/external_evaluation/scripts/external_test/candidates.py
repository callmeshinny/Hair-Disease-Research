"""Part 1A: candidate list with class mapping rules + review sheets for visual location labels.
Output: _filtered/candidates.csv, _filtered/review_sheets/*.jpg"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, os, re
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = f"{EXTERNAL_RAW}"
FZ = f"{FITZ_DIR}"
OUT = f"{ROOT}/_filtered"
os.makedirs(f"{OUT}/review_sheets", exist_ok=True)
rows = list(csv.DictReader(open(f"{ROOT}/all_images.csv")))
C = []  # candidates


def add(r, cls, mapping, rule, location="", group="", **kw):
    C.append(dict(source=r["source"], file_path=r["file_path"], original_file_name=r["original_file_name"],
                  original_label=r["original_label"], original_split=r["original_split"], md5=r["md5"],
                  width=r["width"], height=r["height"], mapped_class=cls, mapping=mapping, rule=rule,
                  location=location, review_group=group, **kw))


def dn_rule(name):
    n = re.sub(r"(-?\d+)?\.(jpg|jpeg|png)$", "", name.lower())
    n = re.sub(r"\.jpg$", "", n)
    if n == "alopecia-areata": return "Alopecia Areata", "certain", "alopecia-areata"
    if n == "telogen-effluvium": return "Telogen Effluvium", "certain", "telogen-effluvium"
    if n in ("tinea-scalp", "kerion") or re.match(r"^13tinea(scalp|capitis)", n): return "Tinea Capitis", "certain", n
    if n == "tt-tonsurans-adult": return "Tinea Capitis", "uncertain", "tt-tonsurans-adult (T. tonsurans, site to check)"
    if n == "psoriasis-scalp": return "Psoriasis", "certain", "psoriasis-scalp"
    if n == "head-lice": return "Head Lice", "certain", "head-lice"
    if n.startswith("androgenic-alopecia"): return "Male Pattern Baldness", "uncertain", n
    if n == "folliculitis-decalvans": return "Folliculitis", "uncertain", n
    if n == "seborrheic-dermatitis" or "sebderm" in n: return "Seborrheic Dermatitis", "if_scalp", n
    if n == "lichen-planus": return "Lichen Planus", "if_scalp", n
    if n == "lichen-planopilaris": return "Lichen Planus", "uncertain", "lichen-planopilaris (scalp LP, not in your list)"
    return None


for r in rows:
    s = r["source"]
    if s.startswith("DermNet"):
        if r["original_label"].startswith("Poison Ivy"):
            add(r, "Contact Dermatitis", "uncertain", "DermNet contact folder: scalp only", group="DN_contact")
            continue
        m = dn_rule(r["original_file_name"])
        if m:
            add(r, m[0], m[1], m[2], group="DN_" + m[0].replace(" ", ""))
    elif s.startswith("GitHub"):
        lab = r["folder_label"]
        cls, mp = {"Psoriasis": ("Psoriasis", "certain"), "Folliculitis": ("Folliculitis", "certain"),
                   "Alopecia": ("Alopecia Areata", "uncertain")}[lab]
        add(r, cls, mp, f"Roy&Protity {lab}", group="GH")
    elif s.startswith("Mendeley"):
        add(r, "Head Lice", "certain", "Mendeley Pediculosis Capitis (microscope single louse/nit -> uncertain)", group="MD")

# Fitzpatrick: visual labels from the earlier session (confirmed/ in external_raw + review/ in fitzpatrick17k_check)
fm = list(csv.DictReader(open(f"{FZ}/hair_scalp/manifest.csv")))
ext_conf = {r["md5"]: r for r in rows if r["source"].startswith("Fitzpatrick")}
for m in fm:
    if not m["file_path"] or m["visual_label"] == "":
        continue
    vis = m["visual_label"]
    loc = {"scalp": "scalp", "face": "not scalp", "body": "not scalp", "unclear": "unclear"}[vis]
    if m["md5hash"] in ext_conf:
        r = dict(ext_conf[m["md5hash"]]); src = "Fitzpatrick17k (confirmed)"
    elif m["group"] == "review" and vis == "scalp":
        p = f"{FZ}/{m['file_path']}"
        with Image.open(p) as im: w, h = im.size
        r = dict(source="Fitzpatrick17k (review, visual=scalp)", file_path=p, original_file_name=os.path.basename(p),
                 original_label=m["fitzpatrick_label"], original_split="", md5=m["md5hash"], width=w, height=h)
    else:
        continue
    mp = "uncertain" if m["fitzpatrick_label"] == "vitiligo" else "certain"
    rule = f"Fitzpatrick '{m['fitzpatrick_label']}' (url {m['url_subfolder'] or m['original_url'][-30:]})"
    add(r, m["mapped_class"], mp, rule, location=loc, group="FZ",
        location_note=f"earlier visual label: {vis}; {m['visual_reason']}; borderline={m['borderline']}")

# review IDs: one per unique md5 inside a group
seen = {}
for g in sorted({c["review_group"] for c in C}):
    k = 0
    for c in sorted([c for c in C if c["review_group"] == g], key=lambda c: (c["mapped_class"], c["original_file_name"])):
        key = (g, c["md5"])
        if key not in seen:
            k += 1; seen[key] = f"{g}{k:03d}"
        c["review_id"] = seen[key]
cols = ["review_id", "source", "file_path", "original_file_name", "original_label", "original_split", "md5", "width", "height",
        "mapped_class", "mapping", "rule", "location", "location_note", "review_group"]
with open(f"{OUT}/candidates.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(C)

font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
T, NC, NR = 210, 6, 5
for g in sorted({c["review_group"] for c in C}):
    if g == "FZ": continue
    uniq = {}
    for c in C:
        if c["review_group"] == g: uniq.setdefault(c["review_id"], c)
    items = sorted(uniq.values(), key=lambda c: c["review_id"])
    for s in range(0, len(items), NC * NR):
        chunk = items[s:s + NC * NR]
        sheet = Image.new("RGB", (NC * T, NR * (T + 20)), "white"); d = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            p = c["file_path"] if c["file_path"].startswith("/") else f"{ROOT}/{c['file_path']}"
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((T - 4, T - 4))
            x, y = (i % NC) * T, (i // NC) * (T + 20)
            sheet.paste(im, (x + (T - im.width) // 2, y + 2))
            d.text((x + 3, y + T + 1), f"{c['review_id']} {c['original_file_name'][:20]}", fill="black", font=font)
        sheet.save(f"{OUT}/review_sheets/{g}_{s // (NC * NR) + 1:02d}.jpg", quality=85)
from collections import Counter
print(Counter((c["review_group"], c["mapped_class"], c["mapping"]) for c in C))
print(len({c['review_id'] for c in C if c['review_group'] != 'FZ'}), "unique images to review")
print(sorted(os.listdir(f"{OUT}/review_sheets")))
