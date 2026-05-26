### Layer Selection for COCO — Jupyter Notebook Guide

The Jupyter notebook `layer_selection_coco_internvl.ipynb` helps identify which model layers best localize the main subject in an image. It analyzes the **top-50 contributing patches per layer** that on average influence the generated output keywords.

Follow the notebook cells step-by-step:

---

#### **1️⃣ Filter COCO Images**
This cell selects images from the COCO dataset containing a **single segmented instance larger than 40k pixels**.

**Required inputs:**
- `instances_json` — path to COCO instance annotations  
- `out_json` — output path for saving filtered image IDs

---

#### **2️⃣ Export Images & Segmentations**
This cell saves:
- Original images  
- Binary segmentation masks  
- Mask overlays on the images  

**Required inputs:**
- `instances_json` — COCO annotation path  
- `ids_jsonl` — JSON list of image IDs from step 1  
- `out_dir` — output directory for saved results  

> Note: The script attempts to retrieve up to `max_images`. Depending on dataset availability, some image IDs may be skipped.

---

#### **3️⃣ Rank LVLM Layers**
This cell ranks layers of the LVLM (defaults to **InternVL3-14B**) based on a given prompt.

**Ensure to configure:**
- `--coco_images_folder` and `--coco_masks_folder`  
  → paths where images & masks were saved in step 2
- Conversation package from your cached InternVL3-14B folder



Our Ranking:
[summary] Layer ranking by IoU (intersection / union)
Images counted: 249
------------------------------------------------------------------------
Rank | Layer |      IoU | Intersection |        Union
------------------------------------------------------------------------
   1 |    30 |   0.3347 |         8383 |        25044
   2 |    36 |   0.3272 |         8241 |        25186
   3 |    39 |   0.3201 |         8106 |        25321
   4 |    29 |   0.3198 |         8100 |        25327
   5 |    35 |   0.3155 |         8017 |        25410
   6 |    31 |   0.3136 |         7981 |        25446
   7 |    34 |   0.3099 |         7909 |        25518
   8 |    40 |   0.3073 |         7857 |        25570
   9 |    38 |   0.3062 |         7836 |        25591
  10 |    44 |   0.3060 |         7833 |        25594
  11 |    33 |   0.3057 |         7827 |        25600
  12 |    28 |   0.3039 |         7791 |        25636
  13 |    46 |   0.2991 |         7696 |        25731
  14 |    43 |   0.2987 |         7689 |        25738
  15 |    42 |   0.2986 |         7686 |        25741
  16 |    32 |   0.2971 |         7656 |        25771
  17 |    37 |   0.2940 |         7595 |        25832
  18 |    41 |   0.2918 |         7550 |        25877
  19 |    26 |   0.2911 |         7536 |        25891
  20 |    45 |   0.2900 |         7515 |        25912
  21 |    24 |   0.2748 |         7205 |        26222
  22 |    27 |   0.2637 |         6975 |        26452
  23 |    25 |   0.2537 |         6764 |        26663
  24 |    47 |   0.2385 |         6438 |        26989
  25 |    22 |   0.2350 |         6361 |        27066
  26 |    20 |   0.1958 |         5474 |        27953
  27 |    23 |   0.1883 |         5298 |        28129
  28 |    14 |   0.1763 |         5009 |        28418
  29 |    17 |   0.1734 |         4939 |        28488
  30 |    18 |   0.1730 |         4930 |        28497
  31 |    12 |   0.1606 |         4625 |        28802
  32 |    21 |   0.1588 |         4581 |        28846
  33 |    19 |   0.1582 |         4567 |        28860
  34 |    16 |   0.1488 |         4330 |        29097
  35 |     0 |   0.1438 |         4202 |        29225
  36 |    15 |   0.1374 |         4038 |        29389
  37 |     5 |   0.1361 |         4005 |        29422
  38 |    13 |   0.1334 |         3934 |        29493
  39 |     1 |   0.1187 |         3546 |        29881
  40 |     4 |   0.1118 |         3360 |        30067
  41 |     2 |   0.1076 |         3246 |        30181
  42 |     9 |   0.1075 |         3245 |        30182
  43 |     7 |   0.1058 |         3199 |        30228
  44 |    11 |   0.1024 |         3105 |        30322
  45 |     3 |   0.1000 |         3039 |        30388
  46 |     8 |   0.0998 |         3033 |        30394
  47 |    10 |   0.0973 |         2964 |        30463
  48 |     6 |   0.0950 |         2900 |        30527
------------------------------------------------------------------------

[summary] Layer ranking by cumulative overlap (Top-K hits inside mask)
Top-K per image: 50
------------------------------------------------------------------------
Rank | Layer |          Overlap (sum of hits)
------------------------------------------------------------------------
   1 |    30 |                           8383
   2 |    36 |                           8241
   3 |    39 |                           8106
   4 |    29 |                           8100
   5 |    35 |                           8017
   6 |    31 |                           7981
   7 |    34 |                           7909
   8 |    40 |                           7857
   9 |    38 |                           7836
  10 |    44 |                           7833
  11 |    33 |                           7827
  12 |    28 |                           7791
  13 |    46 |                           7696
  14 |    43 |                           7689
  15 |    42 |                           7686
  16 |    32 |                           7656
  17 |    37 |                           7595
  18 |    41 |                           7550
  19 |    26 |                           7536
  20 |    45 |                           7515
  21 |    24 |                           7205
  22 |    27 |                           6975
  23 |    25 |                           6764
  24 |    47 |                           6438
  25 |    22 |                           6361
  26 |    20 |                           5474
  27 |    23 |                           5298
  28 |    14 |                           5009
  29 |    17 |                           4939
  30 |    18 |                           4930
  31 |    12 |                           4625
  32 |    21 |                           4581
  33 |    19 |                           4567
  34 |    16 |                           4330
  35 |     0 |                           4202
  36 |    15 |                           4038
  37 |     5 |                           4005
  38 |    13 |                           3934
  39 |     1 |                           3546
  40 |     4 |                           3360
  41 |     2 |                           3246
  42 |     9 |                           3245
  43 |     7 |                           3199
  44 |    11 |                           3105
  45 |     3 |                           3039
  46 |     8 |                           3033
  47 |    10 |                           2964
  48 |     6 |                           2900
------------------------------------------------------------------------
