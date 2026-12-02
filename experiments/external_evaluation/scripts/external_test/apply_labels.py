"""Apply visual location labels (location_labels_raw.txt) to candidates.csv -> labelled.csv
Final mapping certainty:
  - rule 'certain' + scalp                      -> certain
  - rule 'if_scalp' (DN seb derm / lichen planus): clearly scalp -> certain; borderline scalp -> uncertain
  - single nit/louse close-ups (closeup)        -> uncertain
  - tt-tonsurans-adult on scalp                  -> certain
  - rule 'uncertain'                             -> uncertain
include_candidate = location == scalp (everything else is excluded)."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, re
from collections import Counter

ROOT = f"{EXTERNAL_RAW}"
C = list(csv.DictReader(open(f"{ROOT}/_filtered/candidates.csv")))


def ids(s):
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part: continue
        if "-" in part:
            a, b = part.split("-"); out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


lab = {}
for line in open(f"{ROOT}/_filtered/location_labels_raw.txt"):
    if line.startswith("#") or "|" not in line: continue
    f = [x.strip() for x in line.split("|")]
    g = lab.setdefault(f[0], dict(ns=set(), u=set(), b=set(), sc=None, closeup=set(), notes=[]))
    for x in f[1:]:
        m = re.match(r"^(ns|u|b|sc|closeup):\s*(.*)$", x)
        if m:
            k, v = m.groups()
            if k == "sc": g["sc"] = (g["sc"] or set()) | ids(v)
            else: g[k] |= ids(v)
        elif x: g["notes"].append(x)

for c in C:
    g = c["review_group"]; c["borderline"] = ""; c["closeup"] = ""
    if g == "FZ":
        c["borderline"] = "yes" if "borderline=yes" in c["location_note"] else "no"
    else:
        L = lab[g]; n = int(c["review_id"][len(g):])
        if n in L["ns"]: loc = "not scalp"
        elif n in L["u"]: loc = "unclear"
        elif L["sc"] is not None: loc = "scalp" if n in L["sc"] else "not scalp"
        else: loc = "scalp"
        c["location"] = loc
        c["borderline"] = "yes" if (loc == "scalp" and n in L["b"]) else ("no" if loc == "scalp" else "")
        c["closeup"] = "yes" if n in L["closeup"] else ""
        c["location_note"] = "visual (Claude): " + "; ".join(L["notes"])[:0]  # group notes kept in location_labels_raw.txt
    mp = c["mapping"]
    if mp == "if_scalp":
        mp = "certain" if (c["location"] == "scalp" and c["borderline"] != "yes") else "uncertain"
    if c["closeup"] == "yes": mp = "uncertain"
    if "tt-tonsurans" in c["rule"] and c["location"] == "scalp": mp = "certain"
    c["mapping_final"] = mp
    if c["mapped_class"] == "Male Pattern Baldness":
        sex = "female" if "women" in c["original_file_name"] else "male"
        c["location_note"] = f"AGA sex from file name: {sex}"
    c["include_candidate"] = "yes" if c["location"] == "scalp" else "no"

cols = list(C[0].keys())
with open(f"{ROOT}/_filtered/labelled.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(C)
cnt = Counter((c["source"].split(" ")[0], c["mapped_class"], c["location"], c["mapping_final"]) for c in C)
for k in sorted(cnt): print(cnt[k], k)
