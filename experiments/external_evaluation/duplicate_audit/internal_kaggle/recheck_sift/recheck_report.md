# Internal Kaggle duplicate audit - SIFT re-check (2026-12-02)

Strict rule: identical md5, or SIFT+RANSAC >= 8 inliers AND warped NCC >= 0.6. Pairs checked per test image: its 5 nearest train/val images by the earlier min-over-crops pHash (d<=12, any class) + its best same-class match + earlier cross-class candidates.

Visual review of pairs counted as duplicates before but failing the strict rule: 9 reviewed, 2 same photo (22%).

Precision check of the strict rule: 48/48 randomly sampled strict matches are the same photo by eye.

## Per class

| Class | test n | OLD likely dup (d<=8 + cross) | % | NEW strict dup | % | old-likely that fail strict | est. real dup (strict + reviewed rate x failing) | % |
|---|---|---|---|---|---|---|---|---|
| Alopecia Areata | 179 | 175 | 97.8% | 179 | 100.0% | 0 | 179 | 100.0% |
| Contact Dermatitis | 179 | 157 | 87.7% | 178 | 99.4% | 1 | 178 | 99.6% |
| Folliculitis | 178 | 170 | 95.5% | 176 | 98.9% | 0 | 176 | 98.9% |
| Head Lice | 179 | 112 | 62.6% | 168 | 93.9% | 0 | 168 | 93.9% |
| Lichen Planus | 179 | 122 | 68.2% | 156 | 87.2% | 1 | 156 | 87.3% |
| Male Pattern Baldness | 166 | 130 | 78.3% | 151 | 91.0% | 3 | 152 | 91.4% |
| Psoriasis | 169 | 163 | 96.4% | 169 | 100.0% | 0 | 169 | 100.0% |
| Seborrheic Dermatitis | 173 | 126 | 72.8% | 153 | 88.4% | 2 | 153 | 88.7% |
| Telogen Effluvium | 171 | 166 | 97.1% | 169 | 98.8% | 2 | 169 | 99.1% |
| Tinea Capitis | 180 | 88 | 48.9% | 144 | 80.0% | 0 | 144 | 80.0% |
| **ALL** | 1753 | 1409 | 80.4% | 1643 | 93.7% | 9 | 1645 | 93.8% |

Strict duplicates among test images NOT counted as likely before: 243 (by old tier: {'probable_d10': 158, 'possible_d12': 72, 'none': 13})

## Your earlier visual confirmation (exact pairs on the 'likely' and 'borderline d=10' sheets)

| Sheet tier | pairs | pass strict rule | fail | failing pairs (inliers / NCC) |
|---|---|---|---|---|
| likely | 90 | 88 | 2 | contact_dermatitis_0231.jpg~contact_dermatitis_1125.jpg (4/0.61); tinea_capitis_0677.jpg~tinea_capitis_0766.jpg (0/-1.00) |
| borderline_d10 | 12 | 11 | 1 | tinea_capitis_0851.jpg~tinea_capitis_1083.jpg (0/-1.00) |

## Clean-test metrics

| Model | subset | n | accuracy | macro-F1 | errors |
|---|---|---|---|---|---|
| VGG16 | full test | 1753 | 88.82% | 88.53% | 196 |
| VGG16 | clean OLD (drop likely) | 344 | 87.50% | 75.47% | 43 |
| VGG16 | clean NEW strict (drop strict dups) | 110 | 80.91% | 67.46% | 21 |
| VGG16 | clean NEW strict + reviewed (drop strict dups and reviewed-same) | 108 | 80.56% | 63.29% | 21 |
| VGG16 | strict duplicates only | 1643 | 89.35% | 89.12% | 175 |
| InceptionV3 | full test | 1753 | 99.20% | 99.19% | 14 |
| InceptionV3 | clean OLD (drop likely) | 344 | 99.13% | 96.98% | 3 |
| InceptionV3 | clean NEW strict (drop strict dups) | 110 | 100.00% | 100.00% | 0 |
| InceptionV3 | clean NEW strict + reviewed (drop strict dups and reviewed-same) | 108 | 100.00% | 100.00% | 0 |
| InceptionV3 | strict duplicates only | 1643 | 99.15% | 99.14% | 14 |
| DenseNet169 | full test | 1753 | 98.46% | 98.45% | 27 |
| DenseNet169 | clean OLD (drop likely) | 344 | 97.97% | 98.62% | 7 |
| DenseNet169 | clean NEW strict (drop strict dups) | 110 | 96.36% | 93.66% | 4 |
| DenseNet169 | clean NEW strict + reviewed (drop strict dups and reviewed-same) | 108 | 96.30% | 85.33% | 4 |
| DenseNet169 | strict duplicates only | 1643 | 98.60% | 98.56% | 23 |
| MobileNetV2 | full test | 1753 | 98.86% | 98.85% | 20 |
| MobileNetV2 | clean OLD (drop likely) | 344 | 99.42% | 99.62% | 2 |
| MobileNetV2 | clean NEW strict (drop strict dups) | 110 | 98.18% | 98.55% | 2 |
| MobileNetV2 | clean NEW strict + reviewed (drop strict dups and reviewed-same) | 108 | 98.15% | 98.35% | 2 |
| MobileNetV2 | strict duplicates only | 1643 | 98.90% | 98.90% | 18 |

## Extra checks (2026-12-02)

- Newly found strict duplicates (old tier probable_d10 / possible_d12 / none; 243 test images): 32 random pairs reviewed by eye -> 32/32 the same photo (review/new_strict_decisions.csv). The strict rule's matches overall: 48/48 + 32/32 = 80/80 same photo.
- 5 of the 1643 strict matches cross class labels (Seborrheic Dermatitis test image = Contact Dermatitis x3 / Psoriasis x2 train image): same photo with two labels.
- Matches are in train for 1567 test images, val only for 76.
- Clean NEW subset is 110 images, unevenly spread: Tinea Capitis 36, Lichen Planus 23, Seborrheic Dermatitis 20, Male Pattern Baldness 15, Head Lice 11, Folliculitis 2, Telogen Effluvium 2, Contact Dermatitis 1, Alopecia Areata 0, Psoriasis 0. Macro-F1 on it is unstable and not comparable across subsets.
- Limitation: only the 5 nearest pHash neighbours (+ best same-class) of each test image were verified, so duplicates beyond those are not found; the 93.7% is a lower bound in that sense.
