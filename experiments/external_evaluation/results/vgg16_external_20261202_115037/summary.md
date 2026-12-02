# VGG16 on the external test set

Model: `results/vgg16_seed42_20261107_211549/final_model.weights.h5` (rebuilt with `scripts/scin_test/vgg16_model.py`, read-only). Control test on 5 original Kaggle test images: probabilities identical to the training run (max difference 3.1e-07), see `control_test_original_testset.csv`.

Variant A = plain bilinear resize to 224x224, as the training loader (**main result**). Variant B = centre square crop + resize (robustness check). Batch size 8.
CERTAIN = main result; UNCERTAIN reported separately. 95% CI = percentile bootstrap over images (2000 resamples). Balanced accuracy and macro-F1 are over the true classes present in each group.

## About the test set

- 345 images: 272 certain + 73 uncertain, from Fitzpatrick17k, Mendeley (Pediculosis Capitis), DermNet and Roy & Protity. Roboflow was used only in the duplicate check, never for testing.
- Images that duplicate any Kaggle image (train/val/test) were removed (identical md5, or SIFT >= 8 inliers and NCC >= 0.6, plus a visual review of all weak-evidence pairs). Cross-source duplicates were kept once.
- **Location and image quality were checked visually by the author and by Claude; disease labels come from the source atlases/papers and were not re-diagnosed.**
- Only 7 of the 10 classes have external images (certain: 6 classes). Contact Dermatitis, Lichen Planus and Telogen Effluvium have none, so the model can only be wrong when it predicts them.
- Fitzpatrick 'pediculosis lids': FZ019, FZ020, FZ023 excluded (papules on neck/nape, not lice); the other 7 are Head Lice UNCERTAIN (reasons in `external_test_manifest.csv`, column `user_decision`).

## Main metrics (%, 95% CI)

| Group | Variant | n | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|---|---|
| certain | A | 272 | 37.9 (32.4-43.8) | 43.9 (37.8-49.6) | 34.4 (28.4-40.2) |
| certain | B | 272 | 37.1 (31.6-43.0) | 44.8 (38.9-50.7) | 32.9 (27.3-38.0) |
| uncertain | A | 73 | 43.8 (32.9-56.2) | 44.5 (30.7-49.2) | 38.6 (29.1-47.1) |
| uncertain | B | 73 | 45.2 (34.2-56.2) | 48.5 (35.0-59.0) | 40.1 (28.8-51.1) |
| all (certain+uncertain) | A | 345 | 39.1 (34.2-44.1) | 34.5 (30.0-39.0) | 30.1 (25.6-34.1) |
| all (certain+uncertain) | B | 345 | 38.8 (33.9-44.1) | 35.7 (31.2-40.0) | 28.9 (24.8-32.8) |

## Comparison with the Kaggle test set

| Test set | n | Accuracy | Macro-F1 | Comment |
|---|---|---|---|---|
| Original Kaggle test split | 1,753 | 88.82 | 88.53 | inflated: >= 93.7% of test images have a duplicate (augmented copy) in train/val |
| Kaggle test, strict-clean subset | 110 | 80.91 | 67.46 | no Alopecia Areata or Psoriasis, 1 Contact Dermatitis: too unbalanced to interpret |
| **External test, CERTAIN (variant A)** | 272 | **37.9** | **34.4** | 6 classes present |
| External test, UNCERTAIN (variant A) | 73 | 43.8 | 38.6 | uncertain labels |

**The external test is the only fair estimate of how well the model generalises to new images. It is limited to 7 of the 10 classes (6 in the certain group); nothing can be said about Contact Dermatitis, Lichen Planus or Telogen Effluvium.** The Kaggle macro-F1 covers 10 classes and the external macro-F1 covers only the classes present, so the two are not directly comparable.

## CERTAIN - per class (variant A | variant B)

| Class | Support | Recall A | Recall B | F1 A | Note |
|---|---|---|---|---|---|
| Alopecia Areata | 28 | 25/28 = 89.3 | 24/28 = 85.7 | 46.7 |  |
| Folliculitis | 11 | 6/11 = 54.5 | 7/11 = 63.6 | 42.9 |  |
| Head Lice | 60 | 58/60 = 96.7 | 57/60 = 95.0 | 80.0 |  |
| Psoriasis | 83 | 5/83 = 6.0 | 1/83 = 1.2 | 11.0 |  |
| Seborrheic Dermatitis | 31 | 1/31 = 3.2 | 2/31 = 6.5 | 5.0 |  |
| Tinea Capitis | 59 | 8/59 = 13.6 | 10/59 = 16.9 | 21.1 |  |

Per source (certain, variant A | B):

| Source | n | Accuracy A | Accuracy B | By class (A) |
|---|---|---|---|---|
| Fitzpatrick | 50 | 10/50 = 20.0 | 20.0 | Folliculitis 5/9, Psoriasis 4/18, Seborrheic Dermatitis 1/23 |
| Mendeley | 59 | 58/59 = 98.3 | 94.9 | Head Lice 58/59 |
| DermNet | 152 | 33/152 = 21.7 | 23.0 | Alopecia Areata 25/28, Head Lice 0/1, Psoriasis 0/56, Seborrheic Dermatitis 0/8, Tinea Capitis 8/59 |
| Roy & Protity | 11 | 2/11 = 18.2 | 0.0 | Folliculitis 1/2, Psoriasis 1/9 |

Confusion table (certain, variant A; rows = true, columns = predicted, all 10 classes):

| true \ pred | Alopecia Areata | Contact Dermatitis | Folliculitis | Head Lice | Lichen Planus | Male Pattern Baldness | Psoriasis | Seborrheic Dermatitis | Telogen Effluvium | Tinea Capitis |
|---|---|---|---|---|---|---|---|---|---|---|
| Alopecia Areata | 25 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Folliculitis | 0 | 2 | 6 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| Head Lice | 1 | 0 | 0 | 58 | 0 | 1 | 0 | 0 | 0 | 0 |
| Psoriasis | 20 | 23 | 7 | 11 | 1 | 0 | 5 | 5 | 7 | 4 |
| Seborrheic Dermatitis | 3 | 7 | 2 | 5 | 2 | 3 | 2 | 1 | 1 | 5 |
| Tinea Capitis | 30 | 2 | 2 | 8 | 0 | 3 | 1 | 3 | 2 | 8 |

- Variant A: predicted one of the 3 classes with no external images (Contact Dermatitis, Lichen Planus, Telogen Effluvium) for **50/272 = 18.4%** of images (Contact Dermatitis 36, Telogen Effluvium 10, Lichen Planus 4). Mean confidence: correct 0.992 (n=103), wrong 0.926 (n=169); wrong with confidence >= 0.9: 131.
- Variant B: predicted one of the 3 classes with no external images (Contact Dermatitis, Lichen Planus, Telogen Effluvium) for **42/272 = 15.4%** of images (Contact Dermatitis 29, Telogen Effluvium 9, Lichen Planus 4). Mean confidence: correct 0.978 (n=101), wrong 0.922 (n=171); wrong with confidence >= 0.9: 130.

## UNCERTAIN - per class (variant A | variant B)

| Class | Support | Recall A | Recall B | F1 A | Note |
|---|---|---|---|---|---|
| Alopecia Areata | 39 | 16/39 = 41.0 | 16/39 = 41.0 | 51.6 |  |
| Folliculitis | 3 | 3/3 = 100.0 | 3/3 = 100.0 | 60.0 | too few to interpret |
| Head Lice | 16 | 13/16 = 81.2 | 13/16 = 81.2 | 81.2 |  |
| Male Pattern Baldness | 10 | 0/10 = 0.0 | 0/10 = 0.0 | 0.0 |  |
| Seborrheic Dermatitis | 5 | 0/5 = 0.0 | 1/5 = 20.0 | 0.0 | too few to interpret |

Per source (uncertain, variant A | B):

| Source | n | Accuracy A | Accuracy B | By class (A) |
|---|---|---|---|---|
| Fitzpatrick | 10 | 6/10 = 60.0 | 60.0 | Alopecia Areata 0/3, Head Lice 6/7 |
| Mendeley | 6 | 4/6 = 66.7 | 66.7 | Head Lice 4/6 (too few) |
| DermNet | 22 | 7/22 = 31.8 | 36.4 | Alopecia Areata 1/1, Folliculitis 3/3, Head Lice 3/3, Male Pattern Baldness 0/10, Seborrheic Dermatitis 0/5 |
| Roy & Protity | 35 | 15/35 = 42.9 | 42.9 | Alopecia Areata 15/35 |

Confusion table (uncertain, variant A; rows = true, columns = predicted, all 10 classes):

| true \ pred | Alopecia Areata | Contact Dermatitis | Folliculitis | Head Lice | Lichen Planus | Male Pattern Baldness | Psoriasis | Seborrheic Dermatitis | Telogen Effluvium | Tinea Capitis |
|---|---|---|---|---|---|---|---|---|---|---|
| Alopecia Areata | 16 | 6 | 3 | 3 | 0 | 6 | 0 | 0 | 2 | 3 |
| Folliculitis | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Head Lice | 0 | 1 | 1 | 13 | 0 | 1 | 0 | 0 | 0 | 0 |
| Male Pattern Baldness | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0 |
| Seborrheic Dermatitis | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |

- Variant A: predicted one of the 3 classes with no external images (Contact Dermatitis, Lichen Planus, Telogen Effluvium) for **13/73 = 17.8%** of images (Contact Dermatitis 9, Telogen Effluvium 4). Mean confidence: correct 0.964 (n=32), wrong 0.954 (n=41); wrong with confidence >= 0.9: 35.
- Variant B: predicted one of the 3 classes with no external images (Contact Dermatitis, Lichen Planus, Telogen Effluvium) for **10/73 = 13.7%** of images (Contact Dermatitis 6, Telogen Effluvium 4). Mean confidence: correct 0.970 (n=33), wrong 0.934 (n=40); wrong with confidence >= 0.9: 31.

## Variant A vs B

Same predicted class: certain 206/272, uncertain 55/73.

## Pipeline check (not a test result)

The same model and variant-A loader were run on the 60 external scalp images that were EXCLUDED from the test set because augmented copies of them are in the Kaggle data (i.e. photos the model has effectively seen in training): **44/60 = 73.3% correct**, against 37.9% on the clean external images. So the loader and the model work, and the low external score reflects poor generalisation to new photos, not a pipeline error. File: `sanity_kaggle_dup_originals_variantA.csv`.

## Data-leakage illustration

`leakage_examples.png` (300 dpi). Caption (`leakage_examples_caption.txt`):

> Figure: Data leakage in the Kaggle hair-disease dataset.
> Each row shows one photo from a public source (left, black frame) and a selection of its augmented copies (crops, flips, rotations, colour changes) found in the Kaggle dataset, labelled with the Kaggle split of each copy (train = blue, val = orange, test = red). Alopecia Areata: 39 copies (26 train / 7 val / 6 test). Psoriasis: 35 copies (24 train / 4 val / 7 test). Folliculitis: 37 copies (31 train / 4 val / 2 test).
> Because copies of the same photo sit in both the training and the test split, the original test accuracy (88.82%) largely measures recognition of photos already seen in training.
> Key numbers: at least 93.7% of the Kaggle test images (1,643 of 1,753) have a near-duplicate (the same source photo) in train or val. 438 Kaggle Alopecia Areata images trace back to only 16 external originals; Folliculitis 483 images to 20; Psoriasis 250 to 11.
> Method: perceptual hashing to find candidates, confirmed by SIFT + RANSAC (>= 8 inliers and NCC >= 0.6) or by visual review. Copy counts are lower bounds (only the nearest candidates were verified).

## Files

- `predictions_variantA.csv`, `predictions_variantB.csv`: one row per image (true class, prediction, confidence, top-3, all 10 probabilities)
- `metrics.json`: all numbers above (CI, per class, per source, confusion, absent-class predictions, confidence)
- `confusion_{certain,uncertain}_variant{A,B}.csv`
- `most_confident_errors_certain_variantA.png`
- `control_test_original_testset.csv`, `control_test_log.txt`
- `leakage_examples.png` + `leakage_examples_caption.txt`: data-leakage illustration (see above)

