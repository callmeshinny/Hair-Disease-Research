"""Part 2 (2026-12-02): evaluate the trained VGG16 on the approved external test set (EVALUATION ONLY).
Model: results/vgg16_seed42_20261107_211549/final_model.weights.h5, rebuilt with the project's scripts/scin_test/vgg16_model.py
(imported read-only; run with python -B so nothing is written to the project folder).
Variants: A = plain bilinear resize to 224x224 (as the training loader; main result), B = centre square crop + bilinear resize.
Batch size 8. Images are fed as raw RGB 0-255 (preprocess_input is inside the model).

Resume-safe: per-batch predictions are appended (flush + fsync) to OUT/progress_variant{A,B}.csv; on restart files already
there are skipped and a truncated last line is dropped. All other outputs are written to *.tmp and renamed.
Usage: python -B eval_vgg16_external.py OUT_DIR predict|report"""
# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import csv, json, os, sys, time
from collections import Counter
import numpy as np
import pandas as pd

ROOT = f"{EXTERNAL_RAW}"
PROJECT = f"{PROJECT_DIR}"
OUT = sys.argv[1]
CLASSES = ["Alopecia Areata", "Contact Dermatitis", "Folliculitis", "Head Lice", "Lichen Planus", "Male Pattern Baldness",
           "Psoriasis", "Seborrheic Dermatitis", "Telogen Effluvium", "Tinea Capitis"]
ABSENT = ["Contact Dermatitis", "Lichen Planus", "Telogen Effluvium"]
SRC_SHORT = {"DermNet (HF WahajRaza/Dermnet)": "DermNet", "Fitzpatrick17k (confirmed)": "Fitzpatrick",
             "Fitzpatrick17k (review, visual=scalp)": "Fitzpatrick", "GitHub Roy & Protity": "Roy & Protity",
             "Mendeley 32 Curated Categories (Pediculosis Capitis)": "Mendeley"}
SOURCES = ["Fitzpatrick", "Mendeley", "DermNet", "Roy & Protity"]
GROUPS = ["certain", "uncertain"]
FEW = 10
N_BOOT = 2000


def manifest():
    m = pd.read_csv(f"{ROOT}/_filtered/external_test_manifest.csv", dtype=str)
    m = m[m.in_test_set == "yes"].copy()
    m["source_short"] = m.source.map(SRC_SHORT)
    assert m.source_short.notna().all() and m.certainty.isin(GROUPS).all()
    m["path"] = ROOT + "/" + m.file
    assert all(os.path.exists(p) for p in m.path)
    return m.reset_index(drop=True)


def wtext(path, text):
    with open(path + ".tmp", "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def read_progress(p):
    if not os.path.exists(p): return {}
    raw = open(p, "rb").read()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        with open(p + ".tmp", "wb") as fh: fh.write(raw); fh.flush(); os.fsync(fh.fileno())
        os.replace(p + ".tmp", p)
    out = {}
    for r in csv.reader(raw.decode().splitlines()[1:]):
        if len(r) == 1 + len(CLASSES): out[r[0]] = np.array([float(x) for x in r[1:]])
    return out


def step_predict():
    sys.path.insert(0, f"{PROJECT}/scripts/scin_test")
    import tensorflow as tf
    from vgg16_model import load_trained_model

    def load(path, variant):  # identical to scripts/scin_test/step3_predict_scin.py
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        if variant == "B":
            h, w = int(img.shape[0]), int(img.shape[1]); s = min(h, w)
            img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        return tf.cast(tf.image.resize(img, (224, 224), method="bilinear"), tf.float32)

    m = manifest()
    model, class_names, _, wpath = load_trained_model()
    assert class_names == CLASSES, class_names
    print("weights:", wpath, flush=True)
    for v in ("A", "B"):
        p = f"{OUT}/progress_variant{v}.csv"; done = read_progress(p)
        todo = [f for f in m.file if f not in done]
        print(f"variant {v}: done {len(done)}, todo {len(todo)}", flush=True)
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.writer(fh)
            if new: w.writerow(["file"] + CLASSES)
            t0 = time.time()
            for i in range(0, len(todo), 8):
                fs = todo[i:i + 8]
                x = tf.stack([load(f"{ROOT}/{f}", v) for f in fs])
                pr = model(x, training=False).numpy().astype("float64"); pr /= pr.sum(1, keepdims=True)
                w.writerows([[f] + [repr(float(q)) for q in row] for f, row in zip(fs, pr)])
                fh.flush(); os.fsync(fh.fileno())
            print(f"variant {v}: {len(todo)} images in {time.time() - t0:.1f}s", flush=True)
    json.dump({"weights": wpath, "tf": tf.__version__}, open(f"{OUT}/run_info.json", "w"), indent=1)


# ------------------------------------------------------------------ metrics
def mets(y, p):
    from sklearn.metrics import f1_score
    present = sorted(set(y))
    rec = [np.mean(p[y == c] == c) for c in present]
    return dict(accuracy=float(np.mean(y == p)), balanced_accuracy=float(np.mean(rec)),
                macro_f1=float(f1_score(y, p, labels=present, average="macro", zero_division=0)))


def boot(y, p, seed=42):
    rng = np.random.default_rng(seed); n = len(y); vals = {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n); r = mets(y[i], p[i])
        for k in vals: vals[k].append(r[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def pct(x): return f"{100 * x:.1f}"


def step_report():
    from sklearn.metrics import f1_score
    m = manifest()
    preds, M = {}, {"n_images": {g: int((m.certainty == g).sum()) for g in GROUPS}, "bootstrap": f"{N_BOOT} resamples, percentile 95% CI, seed 42",
                    "macro_note": "balanced accuracy and macro-F1 are over the true classes present in the group"}
    for v in ("A", "B"):
        pr = read_progress(f"{OUT}/progress_variant{v}.csv")
        missing = [f for f in m.file if f not in pr]
        if missing: sys.exit(f"variant {v}: {len(missing)} predictions missing - run 'predict' first")
        P = np.stack([pr[f] for f in m.file]); t = m.copy()
        order = np.argsort(-P, axis=1)
        t["pred_class"] = [CLASSES[o[0]] for o in order]; t["confidence"] = P.max(1)
        t["top3"] = ["; ".join(f"{CLASSES[j]} {P[i, j]:.3f}" for j in o[:3]) for i, o in enumerate(order)]
        t["correct"] = t.pred_class == t.mapped_class
        t["pred_absent_class"] = t.pred_class.isin(ABSENT)
        for j, c in enumerate(CLASSES): t[f"p_{c}"] = P[:, j]
        preds[v] = t
        cols = ["file", "md5", "source", "source_short", "original_file_name", "original_label", "mapped_class", "certainty",
                "pred_class", "confidence", "correct", "top3", "pred_absent_class"] + [f"p_{c}" for c in CLASSES]
        t[cols].to_csv(f"{OUT}/predictions_variant{v}.csv.tmp", index=False); os.replace(f"{OUT}/predictions_variant{v}.csv.tmp", f"{OUT}/predictions_variant{v}.csv")

        MV = {}
        for g in GROUPS + ["all (certain+uncertain)"]:
            s = t if g.startswith("all") else t[t.certainty == g]
            y, p = s.mapped_class.values, s.pred_class.values
            present = sorted(set(y))
            r = dict(n=len(s), **mets(y, p), ci95=boot(y, p))
            f1s = f1_score(y, p, labels=present, average=None, zero_division=0)
            r["per_class"] = {c: dict(support=int((y == c).sum()), correct=int(((y == c) & (p == c)).sum()),
                                      recall=float(np.mean(p[y == c] == c)), f1=float(f1s[k]),
                                      too_few_to_interpret=bool((y == c).sum() < FEW)) for k, c in enumerate(present)}
            r["per_source"] = {}
            for src in SOURCES:
                ss = s[s.source_short == src]
                if len(ss) == 0: continue
                r["per_source"][src] = dict(n=len(ss), correct=int(ss.correct.sum()), accuracy=float(ss.correct.mean()),
                                            too_few_to_interpret=len(ss) < FEW,
                                            by_class={c: f"{int(q.correct.sum())}/{len(q)}" for c, q in ss.groupby("mapped_class")})
            cm = pd.crosstab(pd.Categorical(s.mapped_class, present), pd.Categorical(s.pred_class, CLASSES), dropna=False)
            cm.index.name = "true \\ pred"
            if not g.startswith("all"):
                cm.to_csv(f"{OUT}/confusion_{g}_variant{v}.csv.tmp"); os.replace(f"{OUT}/confusion_{g}_variant{v}.csv.tmp", f"{OUT}/confusion_{g}_variant{v}.csv")
            r["confusion"] = {k: {kk: int(vv) for kk, vv in d.items()} for k, d in cm.to_dict(orient="index").items()}
            ab = s[s.pred_absent_class]
            r["predicted_absent_classes"] = dict(n=len(ab), share=float(len(ab) / len(s)), by_pred=ab.pred_class.value_counts().to_dict(),
                                                 by_true=ab.mapped_class.value_counts().to_dict())
            r["pred_distribution"] = s.pred_class.value_counts().to_dict()
            r["mean_confidence"] = dict(correct=float(s[s.correct].confidence.mean()) if s.correct.any() else None,
                                        wrong=float(s[~s.correct].confidence.mean()) if (~s.correct).any() else None,
                                        n_correct=int(s.correct.sum()), n_wrong=int((~s.correct).sum()),
                                        wrong_with_conf_ge_0_9=int(((~s.correct) & (s.confidence >= 0.9)).sum()))
            MV[g] = r
        M[f"variant_{v}"] = MV
        print(f"variant {v}:", {g: (MV[g]["n"], round(MV[g]["accuracy"], 4), round(MV[g]["macro_f1"], 4)) for g in MV}, flush=True)
    agree = preds["A"].pred_class == preds["B"].pred_class
    M["A_vs_B_same_prediction"] = {g: dict(same=int(agree[m.certainty == g].sum()), n=int((m.certainty == g).sum())) for g in GROUPS}
    wtext(f"{OUT}/metrics.json", json.dumps(M, indent=1, default=str))
    error_grid(preds["A"])
    summary(M, preds)


def error_grid(t):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    w = t[(t.certainty == "certain") & ~t.correct].sort_values("confidence", ascending=False).head(16)
    nc = 4; nr = max(1, (len(w) + nc - 1) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 4.4 * nr))
    for ax in np.atleast_1d(axes).ravel(): ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), w.iterrows()):
        ax.imshow(Image.open(r.path).convert("RGB"))
        ax.set_title(f"{r.source_short} {r.md5[:8]}\nTrue: {r.mapped_class}\nPred: {r.pred_class} ({r.confidence:.2f})", fontsize=9, color="darkred")
    fig.suptitle("External test (CERTAIN) - most confident WRONG predictions, variant A (original aspect ratio shown)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{OUT}/most_confident_errors_certain_variantA.tmp.png", dpi=110); plt.close(fig)
    os.replace(f"{OUT}/most_confident_errors_certain_variantA.tmp.png", f"{OUT}/most_confident_errors_certain_variantA.png")


def summary(M, preds):
    A, B = M["variant_A"], M["variant_B"]
    L = ["# VGG16 on the external test set", "",
         f"Model: `results/vgg16_seed42_20261107_211549/final_model.weights.h5` (rebuilt with `scripts/scin_test/vgg16_model.py`, read-only). "
         "Control test on 5 original Kaggle test images: probabilities identical to the training run (max difference 3.1e-07), see `control_test_original_testset.csv`.", "",
         "Variant A = plain bilinear resize to 224x224, as the training loader (**main result**). Variant B = centre square crop + resize (robustness check). Batch size 8.",
         "CERTAIN = main result; UNCERTAIN reported separately. 95% CI = percentile bootstrap over images "
         f"({N_BOOT} resamples). Balanced accuracy and macro-F1 are over the true classes present in each group.", "",
         "## About the test set", "",
         "- 345 images: 272 certain + 73 uncertain, from Fitzpatrick17k, Mendeley (Pediculosis Capitis), DermNet and Roy & Protity. "
         "Roboflow was used only in the duplicate check, never for testing.",
         "- Images that duplicate any Kaggle image (train/val/test) were removed (identical md5, or SIFT >= 8 inliers and NCC >= 0.6, "
         "plus a visual review of all weak-evidence pairs). Cross-source duplicates were kept once.",
         "- **Location and image quality were checked visually by the author and by Claude; disease labels come from the source "
         "atlases/papers and were not re-diagnosed.**",
         "- Only 7 of the 10 classes have external images (certain: 6 classes). Contact Dermatitis, Lichen Planus and Telogen Effluvium "
         "have none, so the model can only be wrong when it predicts them.",
         "- Fitzpatrick 'pediculosis lids': FZ019, FZ020, FZ023 excluded (papules on neck/nape, not lice); the other 7 are Head Lice UNCERTAIN "
         "(reasons in `external_test_manifest.csv`, column `user_decision`).", ""]

    def row(g, v, r):
        ci = r["ci95"]
        return (f"| {g} | {v} | {r['n']} | {pct(r['accuracy'])} ({pct(ci['accuracy'][0])}-{pct(ci['accuracy'][1])}) | "
                f"{pct(r['balanced_accuracy'])} ({pct(ci['balanced_accuracy'][0])}-{pct(ci['balanced_accuracy'][1])}) | "
                f"{pct(r['macro_f1'])} ({pct(ci['macro_f1'][0])}-{pct(ci['macro_f1'][1])}) |")
    L += ["## Main metrics (%, 95% CI)", "", "| Group | Variant | n | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---|---|---|---|---|"]
    for g in GROUPS + ["all (certain+uncertain)"]:
        for v, MV in (("A", A), ("B", B)): L.append(row(g, v, MV[g]))
    L += ["", "## Comparison with the Kaggle test set", "",
          "| Test set | n | Accuracy | Macro-F1 | Comment |", "|---|---|---|---|---|",
          "| Original Kaggle test split | 1,753 | 88.82 | 88.53 | inflated: >= 93.7% of test images have a duplicate (augmented copy) in train/val |",
          "| Kaggle test, strict-clean subset | 110 | 80.91 | 67.46 | no Alopecia Areata or Psoriasis, 1 Contact Dermatitis: too unbalanced to interpret |",
          f"| **External test, CERTAIN (variant A)** | {A['certain']['n']} | **{pct(A['certain']['accuracy'])}** | **{pct(A['certain']['macro_f1'])}** | 6 classes present |",
          f"| External test, UNCERTAIN (variant A) | {A['uncertain']['n']} | {pct(A['uncertain']['accuracy'])} | {pct(A['uncertain']['macro_f1'])} | uncertain labels |", "",
          "**The external test is the only fair estimate of how well the model generalises to new images. It is limited to 7 of the 10 classes "
          "(6 in the certain group); nothing can be said about Contact Dermatitis, Lichen Planus or Telogen Effluvium.** "
          "The Kaggle macro-F1 covers 10 classes and the external macro-F1 covers only the classes present, so the two are not directly comparable.", ""]
    for g in GROUPS:
        L += [f"## {g.upper()} - per class (variant A | variant B)", "",
              "| Class | Support | Recall A | Recall B | F1 A | Note |", "|---|---|---|---|---|---|"]
        for c, d in A[g]["per_class"].items():
            db = B[g]["per_class"][c]
            L.append(f"| {c} | {d['support']} | {d['correct']}/{d['support']} = {pct(d['recall'])} | {db['correct']}/{db['support']} = {pct(db['recall'])} | "
                     f"{pct(d['f1'])} | {'too few to interpret' if d['too_few_to_interpret'] else ''} |")
        L += ["", f"Per source ({g}, variant A | B):", "", "| Source | n | Accuracy A | Accuracy B | By class (A) |", "|---|---|---|---|---|"]
        for s_, d in A[g]["per_source"].items():
            db = B[g]["per_source"][s_]
            L.append(f"| {s_} | {d['n']} | {d['correct']}/{d['n']} = {pct(d['accuracy'])} | {pct(db['accuracy'])} | "
                     + ", ".join(f"{k} {x}" for k, x in d["by_class"].items()) + (" (too few)" if d["too_few_to_interpret"] else "") + " |")
        cm = pd.DataFrame(A[g]["confusion"]).T
        L += ["", f"Confusion table ({g}, variant A; rows = true, columns = predicted, all 10 classes):", "",
              "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for c, rr in cm.iterrows(): L.append(f"| {c} | " + " | ".join(str(int(rr[k])) for k in CLASSES) + " |")
        L.append("")
        for v, MV in (("A", A), ("B", B)):
            ab, mc = MV[g]["predicted_absent_classes"], MV[g]["mean_confidence"]
            L.append(f"- Variant {v}: predicted one of the 3 classes with no external images (Contact Dermatitis, Lichen Planus, Telogen Effluvium) "
                     f"for **{ab['n']}/{MV[g]['n']} = {pct(ab['share'])}%** of images ({', '.join(f'{k} {x}' for k, x in ab['by_pred'].items()) or 'none'}). "
                     f"Mean confidence: correct {mc['correct']:.3f} (n={mc['n_correct']}), wrong {mc['wrong']:.3f} (n={mc['n_wrong']}); "
                     f"wrong with confidence >= 0.9: {mc['wrong_with_conf_ge_0_9']}.")
        L.append("")
    ag = M["A_vs_B_same_prediction"]
    L += ["## Variant A vs B", "", "Same predicted class: " + ", ".join(f"{g} {d['same']}/{d['n']}" for g, d in ag.items()) + ".", ""]
    sp = f"{OUT}/sanity_kaggle_dup_originals_variantA.csv"
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        L += ["## Pipeline check (not a test result)", "",
              f"The same model and variant-A loader were run on the {len(s)} external scalp images that were EXCLUDED from the test set "
              f"because augmented copies of them are in the Kaggle data (i.e. photos the model has effectively seen in training): "
              f"**{int(s.correct.sum())}/{len(s)} = {pct(s.correct.mean())}% correct**, against {pct(A['certain']['accuracy'])}% on the "
              "clean external images. So the loader and the model work, and the low external score reflects poor generalisation to "
              "new photos, not a pipeline error. File: `sanity_kaggle_dup_originals_variantA.csv`.", ""]
    if os.path.exists(f"{OUT}/leakage_examples_caption.txt"):
        L += ["## Data-leakage illustration", "", "`leakage_examples.png` (300 dpi). Caption (`leakage_examples_caption.txt`):", ""]
        L += ["> " + x for x in open(f"{OUT}/leakage_examples_caption.txt").read().strip().split("\n\n")]
        L.append("")
    L += [
          "## Files", "",
          "- `predictions_variantA.csv`, `predictions_variantB.csv`: one row per image (true class, prediction, confidence, top-3, all 10 probabilities)",
          "- `metrics.json`: all numbers above (CI, per class, per source, confusion, absent-class predictions, confidence)",
          "- `confusion_{certain,uncertain}_variant{A,B}.csv`",
          "- `most_confident_errors_certain_variantA.png`",
          "- `control_test_original_testset.csv`, `control_test_log.txt`",
          "- `leakage_examples.png` + `leakage_examples_caption.txt`: data-leakage illustration (see above)", ""]
    wtext(f"{OUT}/summary.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    {"predict": step_predict, "report": step_report}[sys.argv[2]]()
