"""Write external_raw/sources_manifest.csv (one row per source) from all_images.csv
plus metadata gathered on 2026-12-02 (see comments)."""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, json
from collections import Counter

ROOT = f"{EXTERNAL_RAW}"
rows = list(csv.DictReader(open(f"{ROOT}/all_images.csv")))
dup = json.load(open(f"{ROOT}/_scripts/within_source_dup_stats.json"))


def classes(src, key="folder_label"):
    c = Counter(r[key] for r in rows if r["source"] == src)
    return "; ".join(f"{k} {v}" for k, v in sorted(c.items()))


def dupnote(src):
    d = dup[src]
    return (f"quick check (pHash d<=4 incl. mirrored): {d['exact_md5_dups']} exact md5 dup files, "
            f"{d['pairs_phash_le4']} near-identical pairs, {d['pairs_flipped_copy']} mirrored-copy pairs, "
            f"{d['images_in_any_pair']} images involved")


S = [
    dict(source="Fitzpatrick17k (confirmed)", folder="confirmed/",
         url="https://github.com/mattgroh/fitzpatrick17k ; images from atlasdermatologico.com.br and dermaamin.com",
         license="CC BY-NC-SA 3.0 (Fitzpatrick17k annotations); images remain property of the source atlases",
         citation="Groh M. et al., Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset, CVPR Workshops 2021",
         download_date="2026-11/12 (earlier session; copied here by user 2026-12-01)", version="",
         preprocessing="none (original files, md5-verified against Fitzpatrick17k CSV). " + dupnote("Fitzpatrick17k (confirmed)")),
    dict(source="Roboflow Head lice AI v2", folder="Head lice AI.v2i.clip/",
         url="https://universe.roboflow.com/husnas-workspace/head-lice-ai",
         license="CC BY 4.0 (README.dataset.txt)",
         citation="husnas-workspace, 'Head lice AI' dataset v2 (2026-03-26), Roboflow Universe, https://universe.roboflow.com/husnas-workspace/head-lice-ai",
         download_date="2026-12-01 (Roboflow export timestamp)", version="v2 (2026-03-26 11:12pm)",
         preprocessing=("README: auto-orient (EXIF stripped); resize 224x224 fill with center crop; AUGMENTATION 3 versions per "
                        "train image: 50% h-flip, rotation +/-10 deg, brightness +/-8%, exposure +/-13%, blur 0-0.9px. "
                        "File names: 1158 source images = 810 train x3 + 232 valid x1 + 116 test x1; no family crosses splits. "
                        "NO CLASS LABELS in export: all images in folder 'empty'; _tokenization.txt lists 3 classes "
                        "(Dandruff, Hair Louse, Healthy Scalp). " + dupnote("Roboflow Head lice AI v2"))),
    dict(source="Mendeley 32 Curated Categories (Pediculosis Capitis)", folder="Pediculosis Capitis/",
         url="https://data.mendeley.com/datasets/pgd42j3h5c (DOI 10.17632/pgd42j3h5c.2)",
         license="CC BY 4.0 (Mendeley data_licence); note: compiled from Kaggle kelixo25/31-classes-of-skin-disease and ahdasdwdasd/our-normal-skin; images carry atlasdermatologico.com.br watermark",
         citation="Cahyanto, Kurnia Adi (2026), '32 Curated Categories of Skin Disease Images', Mendeley Data, V2, doi: 10.17632/pgd42j3h5c.2",
         download_date="unknown (folder dated 2026-05-01; copied by user)", version="Mendeley V2 (2026-05-05)",
         preprocessing="none stated for the data (augmentation is described only as a training step in 'method'); varied original sizes. " + dupnote("Mendeley 32 Curated Categories (Pediculosis Capitis)")),
    dict(source="GitHub Roy & Protity", folder="Scalp-Hair-Diseases-Detection/",
         url="https://github.com/Mrinmoy-Roy/Scalp-Hair-Diseases-Detection (HEAD 613a7aa, 2022-10-30); paper https://arxiv.org/abs/2301.00122",
         license="NO LICENSE in repo (GitHub API license=null) -> no reuse rights granted by default; images carry DermNet NZ watermark (dermnetnz.org) / Waikato DHB",
         citation="Roy M., Protity A.T., 'Hair and Scalp Disease Detection using Machine Learning and Image Processing', arXiv:2301.00122 (2022)",
         download_date="2026-12-01 (clone)", version="commit 613a7aa",
         preprocessing="none visible (mostly 640x480 originals, watermarked). " + dupnote("GitHub Roy & Protity")),
    dict(source="DermNet (HF WahajRaza/Dermnet)", folder="dermnet_hf/",
         url="https://huggingface.co/datasets/WahajRaza/Dermnet (revision 80b68ce, 2024-03-15)",
         license="NOT STATED on the HF dataset card. Images are watermarked (c)Dermnet.com; appears to be a re-upload of the Kaggle 'Dermnet' dataset (dermnet.com images, copyrighted) - not verified",
         citation="none given on the HF card; cite as: WahajRaza, 'Dermnet', Hugging Face Datasets, https://huggingface.co/datasets/WahajRaza/Dermnet, plus original source dermnet.com",
         download_date="2026-12-02", version="revision 80b68ceaed4eb771ba35305fe120d6784155fe66",
         preprocessing=("none stated; image bytes exported unchanged with original file names (train/test split kept in all_images.csv). "
                        "Only 5 of 23 classes exported. " + dupnote("DermNet (HF WahajRaza/Dermnet)") +
                        "; of 85 exact-md5 groups, 19 span train AND test")),
]
for s in S:
    src = s["source"]
    s["n_images"] = sum(r["source"] == src for r in rows)
    s["classes_with_counts"] = classes(src)
    if src.startswith("DermNet"):
        c = Counter((r["folder_label"], r["original_split"]) for r in rows if r["source"] == src)
        s["classes_with_counts"] = "; ".join(f"{k} {c[(k,'train')]+c[(k,'test')]} (train {c[(k,'train')]}, test {c[(k,'test')]})"
                                             for k in sorted({a for a, _ in c}))
    if src.startswith("Roboflow"):
        c = Counter(r["original_split"] for r in rows if r["source"] == src)
        s["classes_with_counts"] = f"no labels ('empty') {s['n_images']} (train {c['train']}, valid {c['valid']}, test {c['test']}); 1158 unique source images"
cols = ["source", "folder", "url", "license", "citation", "download_date", "version", "preprocessing", "n_images", "classes_with_counts"]
with open(f"{ROOT}/sources_manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(S)
for s in S:
    print(s["source"], s["n_images"], "|", s["classes_with_counts"])
