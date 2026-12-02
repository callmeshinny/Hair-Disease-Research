"""Pipeline positive control (2026-12-02): run the same VGG16 + variant-A loader on external scalp images that were EXCLUDED
from the test set because augmented copies of them are in the Kaggle data. High accuracy here = loader/model are fine and the
low external score reflects generalisation. NOT a test-set result. Usage: python -B sanity_dup_originals.py OUT_DIR"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, f"{PROJECT_DIR}/scripts/scin_test")
import tensorflow as tf
from vgg16_model import load_trained_model
ROOT = f"{EXTERNAL_RAW}"; OUT = sys.argv[1]
a = pd.read_csv(f"{ROOT}/_filtered/candidates_audit.csv", dtype=str)
a = a[(a.include_candidate == "yes") & (a.kaggle_dup_own == "yes") & ~a.source.str.startswith("Roboflow")].drop_duplicates("file_path")
model, C, _, _ = load_trained_model()
def load(p):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    return tf.cast(tf.image.resize(img, (224, 224), method="bilinear"), tf.float32)
paths = [f if f.startswith("/") else f"{ROOT}/{f}" for f in a.file_path]
P = np.concatenate([model(tf.stack([load(p) for p in paths[i:i + 8]]), training=False).numpy() for i in range(0, len(paths), 8)])
a["pred_class"] = [C[i] for i in P.argmax(1)]; a["confidence"] = P.max(1); a["correct"] = a.pred_class == a.mapped_class
a[["review_id", "source", "file_path", "mapped_class", "mapping_final", "kaggle_best_match", "pred_class", "confidence", "correct"]].to_csv(f"{OUT}/sanity_kaggle_dup_originals_variantA.csv", index=False)
print(f"accuracy {a.correct.sum()}/{len(a)} = {a.correct.mean():.3f}")
print(a.groupby("mapped_class").correct.agg(["sum", "count"]).to_string())
