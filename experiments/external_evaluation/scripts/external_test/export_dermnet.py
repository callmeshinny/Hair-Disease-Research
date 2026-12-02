"""Export 5 DermNet classes from the WahajRaza/Dermnet parquet files to
external_raw/dermnet_hf/<class name>/<original file name>.
Image bytes are written unchanged (no re-encoding).
Writes external_raw/dermnet_hf/export_log.csv (split, label, file, md5, collisions)."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, hashlib, json, os, sys
from collections import Counter
import pyarrow.parquet as pq

ROOT = f"{EXTERNAL_RAW}"
PQ = os.path.join(ROOT, "_downloads/dermnet_hf_parquet")
OUT = os.path.join(ROOT, "dermnet_hf")
KEEP = [
    "Hair Loss Photos Alopecia and other Hair Diseases",
    "Psoriasis pictures Lichen Planus and related diseases",
    "Tinea Ringworm Candidiasis and other Fungal Infections",
    "Poison Ivy Photos and other Contact Dermatitis",
    "Scabies Lyme Disease and other Infestations and Bites",
]

files = sorted(f for f in os.listdir(PQ) if f.endswith(".parquet"))
meta = json.loads(pq.ParquetFile(os.path.join(PQ, files[0])).schema_arrow.metadata[b"huggingface"])
names = meta["info"]["features"]["label"]["names"]
keep_ids = {names.index(k): k for k in KEEP}

rows, all_counts = [], Counter()
seen = {}  # (class, filename) -> md5
for fn in files:
    split = fn.split("-")[0]
    pf = pq.ParquetFile(os.path.join(PQ, fn))
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["image", "label"])
        labels = t.column("label").to_pylist()
        im = t.column("image").combine_chunks()
        paths = im.field("path").to_pylist()
        for i, lab in enumerate(labels):
            all_counts[(split, names[lab])] += 1
            if lab not in keep_ids:
                continue
            cls = keep_ids[lab]
            b = im.field("bytes")[i].as_py()
            md5 = hashlib.md5(b).hexdigest()
            orig = paths[i] or f"{md5}.jpg"
            name, note = orig, ""
            key = (cls, name)
            if key in seen:
                if seen[key] == md5:
                    note = "exact duplicate of same name already exported (not written again)"
                    rows.append(dict(split=split, label=cls, original_file_name=orig, file_path="", md5=md5, note=note))
                    continue
                base, ext = os.path.splitext(orig)
                name = f"{base}__{split}_{md5[:8]}{ext}"
                note = "name collision with different image; renamed"
            seen[(cls, name)] = md5
            d = os.path.join(OUT, cls)
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, name)
            with open(p, "wb") as fh:
                fh.write(b)
            rows.append(dict(split=split, label=cls, original_file_name=orig,
                             file_path=os.path.relpath(p, ROOT), md5=md5, note=note))

with open(os.path.join(OUT, "export_log.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
with open(os.path.join(OUT, "all_class_counts.json"), "w") as fh:
    json.dump({f"{s}|{c}": n for (s, c), n in sorted(all_counts.items())}, fh, indent=1)
c = Counter((r["label"], r["split"]) for r in rows)
for k in KEEP:
    print(k, "train", c[(k, "train")], "test", c[(k, "test")])
print("notes:", Counter(r["note"] for r in rows))
