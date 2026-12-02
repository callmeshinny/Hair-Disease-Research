# External evaluation of the VGG16 hair-disease model

## Summary

**What was done**
- Checked the Kaggle hair-disease dataset (`dataset_224_v3`) for duplicates between test and train/val.
- Built an external test set from four public sources, with no image that also appears in the Kaggle data.
- Evaluated the trained VGG16 on it (no retraining).

**Key numbers**
- At least **93.7%** of Kaggle test images (1,643 of 1,753) are augmented copies of train/val images
  (pHash + SIFT, checked by eye). For example, 438 Alopecia Areata images come from only 16 original photos.
- External test: **272 certain + 73 uncertain** scalp images (Fitzpatrick17k, Mendeley, DermNet, Roy & Protity).
- VGG16 accuracy: **88.82%** on the Kaggle test split, but **37.9%** (95% CI 32.4–43.8%) on the external certain
  images. Head Lice and Alopecia Areata are recognised; Psoriasis, Seborrheic Dermatitis and Tinea Capitis mostly fail.
- Contact Dermatitis, Lichen Planus and Telogen Effluvium have no external images, so they could not be tested.

**What is here**: scripts, CSV/JSON/MD tables and text results. **No images** (third-party, evaluation only)
and no model weights.

**How to reproduce**: run `scripts/duplicate_audit/` → `scripts/external_test/` → `scripts/evaluation/`
(order and Python environments in [section 4](#4-how-to-reproduce)). The scripts expect the external images in
`EXTERNAL_RAW` (default `~/Downloads/external_raw`).

---

## Details

This folder documents three things done in November–December 2026:

1. a **data-leakage audit** of the Kaggle hair-disease dataset (`data_processed/dataset_224_v3`),
2. the construction of an **external test set** from public dermatology sources, and
3. the **evaluation of the trained VGG16** (`results/vgg16_seed42_20261107_211549`) on that external test set.

**No images are stored here.** All external images are third-party material used for evaluation only. They must not be
redistributed, and they are excluded by `.gitignore`. This folder contains only scripts, tables (CSV/JSON/MD) and text.
The tables point to the images by file path, md5 and source URL, so the test set can be rebuilt by anyone who downloads
the sources.

---

## 1. Data-leakage audit (Kaggle dataset)

**Question:** do images in the Kaggle test split also appear (as augmented copies) in train or val?

**Method**
- A perceptual hash (pHash) was computed for every image, over 81 crops × mirror, so crops and flips of the same photo
  still match. The nearest train/val neighbours of each test image became candidate pairs.
- Each candidate pair was checked with **SIFT + RANSAC** (affine model) plus **normalised cross-correlation (NCC)** of
  the aligned images.
- **Strict duplicate rule:** identical md5, **or** at least 8 SIFT inliers **and** NCC ≥ 0.6.
- The rule was checked by eye:
  - 80 of 80 random strict matches were the same photo.
  - All 9 pairs that the earlier hash-only audit called duplicates but the strict rule rejected were reviewed: 2 were real duplicates.
  - 88 of 90 pairs on the author's earlier "likely duplicate" sheets pass the strict rule.

**Result: at least 93.7% of the Kaggle test images (1,643 of 1,753) have a near-duplicate in train or val.**
- 1,567 of them match a train image; 76 match only a val image.
- The earlier hash-only estimate was 80.4%. 93.7% is a lower bound, because only the nearest candidates were verified.

| Class | Test images | With a duplicate in train/val |
|---|---|---|
| Alopecia Areata | 179 | 100% |
| Psoriasis | 169 | 100% |
| Contact Dermatitis | 179 | 99.4% |
| Folliculitis | 178 | 98.9% |
| Telogen Effluvium | 171 | 98.8% |
| Head Lice | 179 | 93.9% |
| Male Pattern Baldness | 166 | 91.0% |
| Seborrheic Dermatitis | 173 | 88.4% |
| Lichen Planus | 179 | 87.2% |
| Tinea Capitis | 180 | 80.0% |

Only 110 test images have no strict duplicate. That subset is very unbalanced: no Alopecia Areata or Psoriasis, and
1 Contact Dermatitis. On it, VGG16 reaches 80.91% accuracy and 67.46% macro-F1. The subset is too unbalanced to interpret.

**Where the Kaggle images come from.** The same duplicate check was run between the Kaggle images and the external
sources. Many Kaggle images are augmented copies of a few public atlas photos:

| Kaggle class | Kaggle images | Matched to an external photo | Distinct external originals |
|---|---|---|---|
| Alopecia Areata | 1,193 | 438 (36.7%) | **16** |
| Folliculitis | 1,191 | 483 (40.6%) | 20 |
| Psoriasis | 1,125 | 250 (22.2%) | 11 |
| Lichen Planus | 1,194 | 63 (5.3%) | 2 |
| Telogen Effluvium | 1,144 | 56 (4.9%) | 4 |
| Seborrheic Dermatitis | 1,153 | 49 (4.2%) | 15 |
| Head Lice | 1,194 | 47 (3.9%) | 12 |
| Tinea Capitis | 1,199 | 2 (0.2%) | 1 |
| Contact Dermatitis | 1,192 | 1 (0.1%) | 1 |
| Male Pattern Baldness | 1,108 | 0 | 0 |
| **All** | **11,693** | **1,389 (11.9%)** | **81** |

These are lower bounds: only the sources we searched were checked.

Files: `duplicate_audit/internal_kaggle/` (first audit and SIFT re-check, including all visual-review decisions) and
`duplicate_audit/external_vs_kaggle/` (origin table, Roboflow overlap, review decisions, stage counts).

---

## 2. How the external test set was built

**Sources** (details, URLs, licenses and versions in `external_test/sources_manifest.csv`):

| Source | Used for |
|---|---|
| Fitzpatrick17k (images from atlasdermatologico.com.br / dermaamin.com) | test |
| Mendeley "32 Curated Categories", Pediculosis Capitis | test |
| DermNet (Hugging Face `WahajRaza/Dermnet`, 5 of 23 classes) | test |
| Roy & Protity, GitHub `Scalp-Hair-Diseases-Detection` | test |
| Roboflow "Head lice AI" v2 | **duplicate check only, never tested** (no class labels, many augmented copies) |

**Steps**
1. **Class mapping.** Source labels were mapped to the 10 training classes by fixed rules (`candidates.py`, `apply_labels.py`).
   - **certain** = the source label clearly matches the class, and the image shows the scalp.
   - **uncertain** = the mapping is not clear-cut, the scalp location is borderline, or the image is a single nit/louse close-up.
   - Certain and uncertain are always reported separately; certain is the main result.
2. **Location.** Every image was looked at and labelled scalp / not scalp / unclear. Only scalp images were kept.
   - Labels are in `external_test/location_labels_raw.txt` and in the Fitzpatrick visual-label files.
   - Excluded: Fitzpatrick ear (4) and neck (1) images, and 1 unclear image.
   - Fitzpatrick "pediculosis lids": 3 images were excluded (papules on the neck/nape, not lice). The other 7 are Head Lice **uncertain**.
3. **No overlap with Kaggle.** Every candidate was compared with all 11,693 Kaggle images (train, val and test) using
   the strict rule above. Every weak-evidence pair (550 pairs) was reviewed by eye: 44 were the same photo, 506 were different.
   Images with any Kaggle duplicate were removed.
4. **Cross-source duplicates.** The same photo found in two sources was kept once (highest resolution).
   - The kept copy is "certain" only if all copies are certain.
   - 2 groups were dropped because the sources gave different classes.

**Final external test set: 345 images = 272 certain + 73 uncertain.**

| Class | Certain | Uncertain |
|---|---|---|
| Psoriasis | 83 | 0 |
| Head Lice | 60 | 16 |
| Tinea Capitis | 59 | 0 |
| Seborrheic Dermatitis | 31 | 5 |
| Alopecia Areata | 28 | 39 |
| Folliculitis | 11 | 3 |
| Male Pattern Baldness | 0 | 10 |
| Contact Dermatitis, Lichen Planus, Telogen Effluvium | 0 | 0 |

Files in `external_test/`:
- `external_test_manifest.csv`: one row per test image (source path, md5, class, certainty, location, duplicate info, reviewer decisions).
- `candidates_audit.csv`: every candidate and the stage at which it was dropped.
- `labelled.csv`: the mapping and location label of every candidate.
- `sources_manifest.csv`: the sources.

The location and image quality were checked visually by the author and by Claude (AI assistant). Disease labels come
from the source atlases/papers and were **not** re-diagnosed.

---

## 3. VGG16 results on the external test set

The model is `results/vgg16_seed42_20261107_211549/final_model.weights.h5`, rebuilt with `scripts/scin_test/vgg16_model.py`.
- **Control test first:** 5 original Kaggle test images gave the same probabilities as the training run (max difference 3×10⁻⁷).
- **Variant A** (main): plain bilinear resize to 224×224, as in training. **Variant B**: centre square crop, then resize.
- 95% confidence intervals come from bootstrap (2,000 resamples).

| Test set | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Original Kaggle test split | 1,753 | 88.82% | 88.53% |
| Kaggle test, strict-clean subset | 110 | 80.91% | 67.46% (too unbalanced to interpret) |
| **External, CERTAIN (variant A)** | **272** | **37.9% (95% CI 32.4–43.8)** | **34.4% (28.4–40.2)** |
| External, UNCERTAIN (variant A) | 73 | 43.8% (32.9–56.2) | 38.6% (29.1–47.1) |

Recall per class (certain, variant A):

| Class | Correct | Recall |
|---|---|---|
| Head Lice | 58/60 | 96.7% |
| Alopecia Areata | 25/28 | 89.3% |
| Folliculitis | 6/11 | 54.5% |
| Tinea Capitis | 8/59 | 13.6% |
| Psoriasis | 5/83 | 6.0% |
| Seborrheic Dermatitis | 1/31 | 3.2% |

- 18.4% of certain images are predicted as a class that has no external images (mostly Contact Dermatitis).
- The model is over-confident: mean confidence is 0.99 when right and 0.93 when wrong.
- Variant B gives nearly the same result (37.1%).

**Pipeline check.** The same code was run on 60 external originals whose copies *are* in the Kaggle data. It got 73%
correct. So the low external score reflects poor generalisation to new photos, not a code error.

**Conclusion.** The 88.82% Kaggle test accuracy is inflated by duplicates. The external test is the only fair estimate of
generalisation. It covers only 7 of the 10 classes (6 in the certain group).

All numbers are in `results/vgg16_external_20261202_115037/`: `summary.md`, `metrics.json`, per-image predictions,
and confusion tables. `leakage_examples_caption.txt` is the caption of the leakage figure. The figure itself
(`leakage_examples.png`) and the error grid are images and are kept outside the repository.

`scin_test/` holds the text results of an earlier, separate out-of-distribution test on SCIN phone photos (head/neck).
It is not an external validation and is not comparable with the numbers above. See its `summary.md`.

---

## 4. How to reproduce

### Expected folders (not in the repository)

| Variable at the top of each script | Default | Contents |
|---|---|---|
| `PROJECT_DIR` | this repository (found automatically) | needs `data_processed/dataset_224_v3/` and `results/` |
| `EXTERNAL_RAW` | `~/Downloads/external_raw` | downloaded external sources, plus work folders `_dedup/`, `_filtered/`, `_results/` |
| `FITZ_DIR` | `~/Downloads/fitzpatrick17k_check` | Fitzpatrick17k downloads and the internal audit work folder `duplicate_audit/` |

Set the environment variables `HAIR_PROJECT_DIR`, `EXTERNAL_RAW` or `FITZ_DIR` to use other locations. Scripts in
`scripts/fitzpatrick/` take their paths as command-line arguments instead.

### Python environments

| Used for | Packages (versions used) |
|---|---|
| Hashing, SIFT and tables (`scripts/duplicate_audit`, `scripts/external_test`, `scripts/fitzpatrick`) | Python 3.12, opencv-python 5.1.0, numpy 2.5.5, Pillow 13.0.0, imagehash 4.3.2, scipy 1.18.1, certifi |
| Model (`scripts/evaluation`, `scripts/scin_test`) | Python with TensorFlow 2.20.0 (Anaconda), numpy 2.3.5, pandas 2.2.3, scikit-learn 1.6.1, Pillow 11.1.0, matplotlib 3.10.1 |

Run scripts with `python -I` (audit) or `python -B` (model) from a neutral folder, so nothing is written into the
project's data or results folders.

### Order

**A. Fitzpatrick17k scalp candidates** (`scripts/fitzpatrick/`, run with `FITZ_DIR` as root):
1. `analyze.py` / `folders.py`: explore the Fitzpatrick17k labels and image URLs.
2. `select.py fitzpatrick17k.csv selection.json`
3. `download.py selection.json ROOT`, then `dermaamin_recover.py ROOT` (retry failed downloads).
4. `hash_train.py <dataset_224_v3> ROOT/train_hashes.npz`, then `dupcheck.py` and `dupcheck_crops.py ROOT <dataset>`.
5. `sheets.py`: contact sheets for the visual labels (`visual_labels*_raw.txt`).
6. `manifest.py ROOT` → `hair_scalp/manifest.csv`

**B. Internal Kaggle audit** (`scripts/duplicate_audit/`):
1. `hash_all.py <dataset_224_v3> hashes_all.npz`
2. `distances.py hashes_all.npz distances.npz`
3. `calib_sheet.py` (optional visual calibration)
4. `clean_metrics.py` → `test_duplicate_audit.csv`, `clean_test_metrics.json`
5. `recheck.py sheets`, then `pairs`, `verify`, `sample`, `precision`, `report`.
   - Writes `recheck_sift/`. The `sheets` step needs the earlier audit sheet images, which are not in the repository.
   - Visual decisions are the `review/*decisions.csv` files.

**C. External test set** (`scripts/external_test/`):
1. `inventory.py`, then `sources_manifest.py`
2. `export_dermnet.py`: needs the Hugging Face parquet files of `WahajRaza/Dermnet`.
3. `hash_ext.py`, then `distances_ext.py`: uses `hashes_all.npz` from step B1.
4. `candidates.py`: visual location labels go into `location_labels_raw.txt`.
5. `apply_labels.py` → `labelled.csv`
6. `calibrate_sift.py`, `pair_sheet.py` (optional calibration of the SIFT check; `sift_verify.py` is a helper module).
7. `dedup.py` (resumable)
8. `review_pairs.py extra`, `list`, `sheets`, then a visual review that writes `decisions.csv`, then `review_pairs.py final`.
9. `build_test_set.py`: test-set copies, manifest, stage counts, origin table, contact sheets.

**D. Evaluation** (`scripts/evaluation/`, TensorFlow environment):
1. `../../../../scripts/scin_test/step2_control_test.py OUT`: the 5-image control test.
2. `eval_vgg16_external.py OUT predict` (resumable), then `sanity_dup_originals.py OUT`, then `leakage_figure.py OUT`.
3. `eval_vgg16_external.py OUT report`: writes `metrics.json`, predictions, confusion tables and `summary.md`.

All long jobs append their progress to files and skip finished work on restart. Final files are written under a
temporary name and then renamed.

---

## 5. Limitations

- **Labels:** disease labels come from the source atlases and papers. They were mapped to the 10 Kaggle classes by
  rules, not re-diagnosed by a clinician. Some mappings are uncertain and are reported separately.
- **Location and quality:** the scalp location and image quality were checked visually by the author and by an AI
  assistant (Claude), not by a dermatologist.
- **Missing classes:** there are no external images for Contact Dermatitis, Lichen Planus or Telogen Effluvium. Male
  Pattern Baldness has only uncertain images. Results say nothing about these classes. Macro-F1 is computed only over
  the classes present, so it is not directly comparable with the 10-class Kaggle macro-F1.
- **Small classes and source effects:** Folliculitis has 11 certain images. Some classes come mostly from one
  source: DermNet provides all certain Tinea Capitis and 56 of 83 Psoriasis images, and Mendeley provides 59 of 60
  certain Head Lice. Per-source results are in `summary.md`.
- **Duplicate search is a lower bound:** only the nearest hash candidates were verified with SIFT. Some duplicates
  between Kaggle and the external sources may remain undetected.
- **Licenses** (from `external_test/sources_manifest.csv`). All images are used for evaluation only and are **not**
  redistributed:

  | Source | License |
  |---|---|
  | Fitzpatrick17k | CC BY-NC-SA 3.0 for the annotations; the images remain the property of the source atlases |
  | Mendeley "32 Curated Categories" | CC BY 4.0. It is compiled from Kaggle datasets, and the images carry an atlasdermatologico.com.br watermark. |
  | DermNet (Hugging Face `WahajRaza/Dermnet`) | **no license stated**. The images are watermarked ©Dermnet.com (copyrighted). |
  | Roy & Protity GitHub repository | **no license** (no reuse rights granted). The images carry a DermNet NZ watermark. |
  | Roboflow "Head lice AI" v2 | CC BY 4.0 (duplicate check only) |

- **Paths in the tables** start with `~/` (the user's home folder) or are relative to `EXTERNAL_RAW`.

## Folder layout

```
README.md
scripts/
  fitzpatrick/       Fitzpatrick17k selection, download, duplicate check, visual-label files
  duplicate_audit/   internal Kaggle audit (pHash) and SIFT re-check
  external_test/     external test set: inventory, hashing, mapping, dedup, visual review, build
  evaluation/        VGG16 evaluation, pipeline check, leakage figure
duplicate_audit/
  internal_kaggle/   test_duplicate_audit.csv, clean_test_metrics.json, recheck_sift/ (report, tables, review decisions)
  external_vs_kaggle/ kaggle_origin_table.md/.json, roboflow_overlap.json, stage_counts.md, review/ (pairs + decisions)
external_test/       manifest, candidates audit, labels, sources manifest
results/vgg16_external_20261202_115037/   metrics, predictions, confusion tables, summary, figure caption
scin_test/           earlier SCIN out-of-distribution test (text results only)
```
