Stages: mapped -> on scalp -> not a Kaggle duplicate -> after cross-source dedup (one image per duplicate group).
Stages 1-3 use each image's own certainty; the last stage uses the kept image's group certainty (certain only if all duplicates are certain). The 10 Fitzpatrick 'pediculosis lids' images (formerly pending_review): 3 excluded at 'on scalp' (neck/nape papules, user decision), 7 counted as UNCERTAIN Head Lice.

### CERTAIN (main result)

| Class | Source | mapped | on scalp | not a Kaggle dup | after cross-source dedup |
|---|---|---|---|---|---|
| Alopecia Areata | DermNet | 83 | 55 | 37 | 28 |
| Folliculitis | Fitz | 13 | 11 | 10 | 9 |
| Folliculitis | RoyProtity | 15 | 11 | 2 | 2 |
| Head Lice | DermNet | 3 | 3 | 1 | 1 |
| Head Lice | Mendeley | 74 | 69 | 68 | 59 |
| Psoriasis | DermNet | 88 | 64 | 63 | 56 |
| Psoriasis | Fitz | 29 | 25 | 24 | 18 |
| Psoriasis | RoyProtity | 25 | 17 | 9 | 9 |
| Seborrheic Dermatitis | DermNet | 12 | 12 | 9 | 8 |
| Seborrheic Dermatitis | Fitz | 29 | 29 | 27 | 23 |
| Telogen Effluvium | DermNet | 4 | 4 | 0 | 0 |
| Tinea Capitis | DermNet | 72 | 65 | 64 | 59 |
| **All** | | **447** | **365** | **314** | **272** |

### UNCERTAIN

| Class | Source | mapped | on scalp | not a Kaggle dup | after cross-source dedup |
|---|---|---|---|---|---|
| Alopecia Areata | DermNet | 0 | 0 | 0 | 1 |
| Alopecia Areata | Fitz | 3 | 3 | 3 | 3 |
| Alopecia Areata | RoyProtity | 45 | 41 | 39 | 35 |
| Contact Dermatitis | DermNet | 260 | 0 | 0 | 0 |
| Folliculitis | DermNet | 12 | 11 | 3 | 3 |
| Head Lice | DermNet | 3 | 3 | 3 | 3 |
| Head Lice | Fitz | 10 | 7 | 7 | 7 |
| Head Lice | Mendeley | 8 | 8 | 8 | 6 |
| Lichen Planus | DermNet | 96 | 2 | 0 | 0 |
| Male Pattern Baldness | DermNet | 12 | 12 | 12 | 10 |
| Seborrheic Dermatitis | DermNet | 81 | 5 | 5 | 5 |
| **All** | | **530** | **92** | **80** | **73** |

### Per class (certain / uncertain)

| Class | mapped | on scalp | not a Kaggle dup | after cross-source dedup |
|---|---|---|---|---|
| Alopecia Areata | 83 / 48 | 55 / 44 | 37 / 42 | 28 / 39 |
| Contact Dermatitis | 0 / 260 | 0 / 0 | 0 / 0 | 0 / 0 |
| Folliculitis | 28 / 12 | 22 / 11 | 12 / 3 | 11 / 3 |
| Head Lice | 77 / 21 | 72 / 18 | 69 / 18 | 60 / 16 |
| Lichen Planus | 0 / 96 | 0 / 2 | 0 / 0 | 0 / 0 |
| Male Pattern Baldness | 0 / 12 | 0 / 12 | 0 / 12 | 0 / 10 |
| Psoriasis | 142 / 0 | 106 / 0 | 96 / 0 | 83 / 0 |
| Seborrheic Dermatitis | 41 / 81 | 41 / 5 | 36 / 5 | 31 / 5 |
| Telogen Effluvium | 4 / 0 | 4 / 0 | 0 / 0 | 0 / 0 |
| Tinea Capitis | 72 / 0 | 65 / 0 | 64 / 0 | 59 / 0 |
| **All** | 447 / 530 | 365 / 92 | 314 / 80 | 272 / 73 |

Duplicate groups excluded because sources disagree on the class: 2
- [('DermNet', 'Seborrheic Dermatitis', 'seborrheic-dermatitis-127.jpg'), ('DermNet', 'Psoriasis', 'psoriasis-scalp-68.jpg')]
- [('DermNet', 'Psoriasis', 'psoriasis-scalp-69.jpg'), ('Fitz', 'Seborrheic Dermatitis', '496653353ce67e4d910bf28c822edf59.jpg')]
