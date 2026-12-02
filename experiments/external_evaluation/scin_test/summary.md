# VGG16 on SCIN head/neck photos — out-of-distribution robustness test

**Date:** 2026-11-29
**Model:** `results/vgg16_seed42_20261107_211549/final_model.weights.h5` (no retraining)
**New data:** SCIN (Google Skin Condition Image Network) v1.0.0, `~/Downloads/SCIN_dataset.zip`
**Scripts:** `scripts/scin_test/` (step1_coarse_filter.py, step1c_visual_labels.py, step2_select_set.py,
step2_control_test.py, step3_predict_scin.py, vgg16_model.py)

> **What this test is:** an **out-of-distribution robustness test**. The model was trained on hair/scalp images
> (10 classes). SCIN is a general dermatology dataset of crowdsourced phone photos. Here it is tested on
> **head/neck skin** photos (mostly neck and face), and only **5 of the 10 classes overlap**.
> This is **not** an external validation accuracy, and the numbers below must **not** be compared directly
> with the 88.82% test accuracy on `dataset_224_v3`.

## 1. Control test (is the code correct?)
5 images from the original test set (`data_processed/dataset_224_v3/test/`, 5 classes, seed 42):
4/5 correct. The one error (`psoriasis_0958.jpg` → Contact Dermatitis, 0.809) is the **same error the training
run made**. The re-computed probabilities match the saved `test_predictions.csv` with a **max difference of
1.5e-7**. So model rebuild, weights, preprocessing (inside the model, raw 0–255 input) and class order are correct:
**differences on SCIN come from the data, not from the code.**
File: `control_test_original_testset.csv`.

## 2. How the SCIN image set was built
1. **Classes (5 clean mappings, SCIN label → training class):**
   Allergic Contact Dermatitis / Irritant Contact Dermatitis / CD - Contact dermatitis / Contact dermatitis, NOS → Contact Dermatitis;
   Folliculitis → Folliculitis; Psoriasis (plain only, not Inverse psoriasis) → Psoriasis;
   Seborrheic Dermatitis → Seborrheic Dermatitis; Lichen planus/lichenoid eruption → Lichen Planus.
   "Tinea" was skipped (body ringworm, not tinea capitis). Alopecia Areata, Male Pattern Baldness,
   Telogen Effluvium and Head Lice have no SCIN equivalent.
2. **Coarse filter (CSV):** `body_parts_head_or_neck = YES` and top dermatologist label maps to one of the 5 classes
   → 137 cases / 310 images (only these were extracted, to `~/Downloads/SCIN_scalp_candidates/`).
   SCIN has **no scalp-specific or free-text location field**.
3. **Visual location label** (by Claude, every image): body 182, neck/ear 91, face 24, unclear 9, scalp 4
   (`scin_location_labels.csv`, contact sheets `contact_sheet_scalp.png` / `contact_sheet_unclear.png`).
   "Body" images (arm/leg/torso) were removed; one more case (#87/#88) was removed because the hair looked
   like body hair.
4. **One image per case** (64 cases): the close-up shot, or a visual choice where another image showed the lesion
   more clearly (11 cases). See `scin_headneck_selected.csv` (column `selection`).
5. **Tie rule — CLASS-LEVEL:** SCIN weights are **summed per mapped class first** (unmapped SCIN labels stay
   separate). **Main set** = top class weight ≥ 0.5 **and** no tie **and** top class is one of the 5 classes.
   Everything else = **ambiguous group** (not in the main metrics).
   → **Main set 36 images, ambiguous group 28 images.**

| Main set (36) | scalp | face | neck/ear | unclear | total |
|---|---|---|---|---|---|
| Contact Dermatitis | 0 | 3 | 23 | 0 | **26** |
| Folliculitis | 0 | 0 | 1 | 1 | 2 |
| Psoriasis | 0 | 0 | 2 | 0 | 2 |
| Seborrheic Dermatitis | 1 | 3 | 1 | 1 | 6 |
| Lichen Planus | 0 | 0 | 0 | 0 | **0** |

**Important limits of the main set:**
- It is **dominated by Contact Dermatitis (26/36)** and contains **only 1 scalp image**, so the overall accuracy
  mostly reflects **Contact Dermatitis on neck/face skin**, not scalp disease.
- **Lichen Planus has 0 main-set images; Folliculitis and Psoriasis have 2 each** — their numbers are reported
  but are **too few to interpret**. Seborrheic Dermatitis (6) is also very small.
- Labels come from SCIN dermatologists looking at phone photos (often uncertain, weights < 1).

## 3. Resize variants (sensitivity check)
The resize method used to create `dataset_224_v3` (raw photos → 224×224) **was not recorded** (the
`preprocessing/` folder is empty). SCIN photos are mostly 810×1080 (portrait).
- **Variant A (primary):** plain bilinear resize to 224×224, the same as the training loader
  (`image_dataset_from_directory(image_size=(224,224))`); this stretches the photo.
- **Variant B (robustness check):** center-crop to a square (shorter side), then bilinear resize to 224×224.

## 4. Results — main set (36 images)

| Metric | Variant A (primary) | Variant B (crop) |
|---|---|---|
| **Overall accuracy** | **13/36 = 36.1%** | 13/36 = 36.1% |
| Contact Dermatitis recall | 13/26 = 50.0% | 13/26 = 50.0% |
| Seborrheic Dermatitis recall | 0/6 | 0/6 |
| Folliculitis recall *(too few to interpret)* | 0/2 | 0/2 |
| Psoriasis recall *(too few to interpret)* | 0/2 | 0/2 |
| Lichen Planus recall *(no images)* | – (0/0) | – (0/0) |
| Accuracy on scalp *(n=1)* | 0/1 | 0/1 |
| Accuracy on face | 1/6 | 1/6 |
| Accuracy on neck/ear | 12/27 = 44.4% | 12/27 = 44.4% |
| Accuracy on unclear *(n=2)* | 0/2 | 0/2 |
| Predictions of a hair-only class (main) | 4/36 (11%) | 5/36 (14%) |
| Predictions of a hair-only class (all 64) | 10/64 (16%) | 13/64 (20%) |
| Mean confidence, correct | 0.991 | 0.989 |
| Mean confidence, wrong | 0.926 | 0.958 |
| Same prediction in A and B | 27/36 main, 49/64 all | |

Reference point: always predicting "Contact Dermatitis" would score 26/36 = 72% on this main set, because of
the class imbalance. The model's 36% is far below that, so it does **not** recognise Contact Dermatitis reliably here.

**Confusion table, Variant A (rows = true, columns = predicted)** — also in `confusion_main_variantA.csv`:

| true \ pred | Alopecia Areata | Contact Derm. | Folliculitis | Head Lice | Lichen Planus | Male Pattern Bald. | Psoriasis | Seborrheic Derm. | Telogen Effl. | Tinea Capitis |
|---|---|---|---|---|---|---|---|---|---|---|
| Contact Dermatitis (26) | 1 | **13** | 4 | 0 | 0 | 2 | 0 | 0 | 0 | 6 |
| Folliculitis (2) | 0 | 1 | **0** | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Lichen Planus (0) | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 0 | 0 | 0 |
| Psoriasis (2) | 0 | 1 | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 1 |
| Seborrheic Dermatitis (6) | 1 | 4 | 0 | 0 | 0 | 0 | 0 | **0** | 0 | 1 |

Variant B confusion: `confusion_main_variantB.csv` (Contact Dermatitis row: 13 correct, 7 Folliculitis,
4 Tinea Capitis, 2 Male Pattern Baldness).

**Hair-only class predictions (Variant A, all 64 images):** Alopecia Areata 4, Male Pattern Baldness 3,
Telogen Effluvium 2, Head Lice 1. These classes cannot be correct on this data.

## 5. Ambiguous group (28 images, not in the main metrics)
Prediction matches the class-level top class(es): **12/28 (A)**, 10/28 (B).
Prediction matches any mapped class in the SCIN label list: 13/28 (A), 11/28 (B).
Details: `predictions_variantA.csv` / `predictions_variantB.csv` (columns `amb_match_top`, `amb_match_any_mapped`).

## 6. Observations
- **Prediction collapse toward a few classes:** on all 64 images the model predicts mostly Contact Dermatitis (32),
  Folliculitis (10) and **Tinea Capitis (10)**. It never predicts Psoriasis or Lichen Planus. Seborrheic
  Dermatitis is predicted only twice (once in the main set, wrong: true Folliculitis; once in the ambiguous group).
- **Seborrheic Dermatitis is never recognised (0/6)**, including the single clear scalp image (#212, predicted
  Contact Dermatitis at 1.00). Most Seb. Derm. images are predicted as Contact Dermatitis.
- **Contact Dermatitis on the neck is often called Tinea Capitis or Folliculitis**, typically on close-ups of
  red patches/papules without visible hair.
- **Very over-confident when wrong:** mean confidence of wrong predictions is 0.93 (A) / 0.96 (B); many errors
  have confidence ≈ 1.00 (see `most_confident_errors_variantA.png`). The softmax confidence is not a useful
  warning signal on this kind of data.
- **Resize method barely matters for accuracy** (13/36 in both), but 9/36 main-set predictions change between A
  and B, so individual predictions are unstable.
- **Images look very different from the training data:** neck/face skin instead of scalp, clothing, earrings,
  black privacy masks, varied lighting, and portrait photos stretched to a square.

## 7. Conclusion
On general head/neck skin photos the scalp-trained VGG16 does not transfer well: 36% on a small,
Contact-Dermatitis-dominated main set, systematic confusion toward Contact Dermatitis / Tinea Capitis /
Folliculitis, hair-only predictions in 16–20% of all images, and high confidence on wrong answers.
Because SCIN contains almost no scalp images (1 in the main set), this test **cannot** tell us how well the model
works on real-world scalp photos; it only shows that it is **not robust outside its training domain**.

## 8. Files in this folder
| File | Content |
|---|---|
| `predictions_variantA.csv`, `predictions_variantB.csv` | per image: file, case_id, SCIN weighted labels, group, location, true class, predicted class, confidence, top-3, all 10 probabilities |
| `confusion_main_variantA.csv`, `confusion_main_variantB.csv` | 5 true × 10 predicted, main set |
| `metrics.json` | all numbers above, both variants |
| `most_confident_errors_variantA.png` | 12 most confident wrong predictions (main set) |
| `main_set_grid_variantA.png` | all 36 main-set images with true/pred labels |
| `control_test_original_testset.csv` | Step 2 control test |
| `scin_headneck_candidates.csv`, `scin_location_labels.csv`, `scin_headneck_selected.csv` | filtering steps |
| `contact_sheet_scalp.png`, `contact_sheet_unclear.png` | visual location check |
