# Ego — InternVL3 (14B) Implementation

This repository contains the implementation of **Ego using the InternVL3-14B model**, including all code, data preparation utilities, and evaluation resources required to reproduce the experiments.

> 📄 **Paper:** [Ego: Embedding-Guided Personalization of Vision-Language Models](https://arxiv.org/abs/2603.09771)

---

## Teaser

![Teaser Figure](teaser.png)
*Ego requires neither additional training nor external modules. Given a test image, the LVLM in Ego accesses internal concept memories in context to recall and reason about known subjects in the image. Ego achieves SOTA performance in all single-conept, multi-concept and video settings.*

---

The repository provides:

* Implementation of the Ego method
* Scripts to reproduce experimental data splits
* Evaluation pipelines for multiple tasks
* Preprocessed resources for RAP and VQA datasets
* Optional automatic layer selection procedure

---

# Repository Structure

```
Ego_code/
│
├── Method/
│   ├── InternVL3/                     # Main implementation and evaluation scripts
│   └── Preliminary Layer Selection/   # Optional LVLM layer selection procedure
│
├── Data Preparation/                  # Scripts and instructions to reproduce dataset splits
│
├── VQA JSONs/                         # Visual Question Answering annotations
│
├── RAP Dataset/
│   └── rap_dataset.zip                # Preprocessed RAP multi-concept dataset
│
└── requirements.txt                   # Python dependencies
```

---

# Installation

Install the required Python dependencies:

```bash
conda create -n ego-test python -y
conda activate ego-test
pip install -r requirements.txt
```

---

# Dataset Preparation

To reproduce the experimental setup, you must generate the **fixed dataset splits used in our experiments**.

Multi-concept datasets (e.g., RAP) are already provided and **require no additional preparation**.

Single-concept datasets require running the provided preparation script.

---

## 1. Download Required Datasets

Download the following datasets:

### MyVLM

Repository:
https://github.com/snap-research/MyVLM
(Google Drive download link provided in the repo)

---

### Yo'LLaVA

Repository:

https://github.com/WisconsinAIVision/YoLLaVA

Clone with Git LFS enabled.

---

### RAP and This-Is-My Dataset


You can download the multi-concept RAP dataset and the This-is-my dataset from the link below to generate the fixed splits:

https://drive.google.com/drive/folders/1Bm0jNSk9XyWlstF4-m1LP-zl536ERxTM?usp=sharing

---

## 2. Generate Fixed Splits

Run the data preparation script with command-line arguments:

```bash
python prepare_data.py \
  --train_src PATH/TO/TRAIN \
  --val_src PATH/TO/VAL \
  --json_split PATH/TO/SPLIT.json \
  --view 1
```

### Arguments

| Argument       | Description                                       |
| -------------- | ------------------------------------------------- |
| `--train_src`  | Path to dataset's original training split         |
| `--val_src`    | Path to original validation split                 |
| `--json_split` | JSON split file (provided in `data_splits_jsons`) |
| `--view`       | Number of training reference views: `1` or `5`   |

### Example (MyVLM, 5 views)

```bash
python prepare_data.py \
  --train_src dataset/myvlm/data \
  --val_src dataset/myvlm/data \
  --json_split "Data Preparation/Data split jsons/myvlm_5views_split.json" \
  --view 5
```

Use the matching JSON for the chosen view count:

* `myvlm_1view_split.json` → `--view 1`
* `myvlm_5views_split.json` → `--view 5`

---

### Important Notes

* Multi-concept datasets **do not require preparation**
* Validation splits for **Yo'LLaVA and This-Is-My** are identical for 1-view and 5-view configurations
* Images are automatically resized to **448 × 448**
* Split generation may take **a while to complete**

---

## Output Format

After running the script, each concept will contain:

* **Training split** with `view` images
* **Validation split** containing all dataset images

Validation filenames are labeled:

```
_positive
_negative
```

depending on whether the concept is present.

---

# Expected Dataset Folder Structure

### Yo'LLaVA

```
yollava/
├── yollava_1view_split.json
├── yollava_5views_split.json
└── yollava-data/
    ├── yollava-visual-qa.json
    ├── train/
    ├── train_1view/
    ├── train_5view/
    ├── validation/
    ├── validation_1view/
    └── validation_5view/
```

---

### MyVLM

```
myvlm/
├── myvlm_1view_split.json
├── myvlm_5views_split.json
├── data/
├── train_1view/
├── train_5view/
├── validation_1view/
└── validation_5view/
```

---

### RAP

```
rap/
├── train_1view/
└── validation_1view/
```

Provided directly with the supplementary material.

---

### This-Is-My

```
this-is-my/
├── this-is-my_1view_split.json
├── this-is-my_5views_split.json
├── data/
│   ├── train/
│   ├── train_1view/
│   ├── train_5views/
│   ├── validation/
│   ├── validation_1view/
│   └── validation_5views/
│
├── multi-concept/
│   ├── train_1view/
│   ├── train_5views/
│   ├── validation/
│   ├── validation_1view/
│   └── validation_5views/
│
├── this-is-my-visual-qa-multi-concept.json
├── this-is-my-visual-qa-video.json
└── eval_segments/
```

---

# Running the Method

All experiments are executed from:

```
Method/InternVL3
```

---

## 1. Configure API Key

For VQA tasks, add your API key inside:

```
config.ini
```

---

## 2. Run Experiments

### Detection

```bash
python main.py \
--dataset='yollava' \
--task='detection' \
--num_training_views 5 \
--train_folder "PATH/yollava/yollava-data/train_5view/" \
--validation_folder "PATH/yollava/yollava-data/validation_5view/"
```

---

### Multi-Concept Detection

```bash
python main.py \
--dataset='rap' \
--task='detection_multi_concept' \
--num_training_views 1 \
--train_folder "PATH/rap/train_1view/" \
--validation_folder "PATH/rap/validation_1view/"
```

---

### Visual Question Answering

```bash
python main.py \
--dataset='yollava' \
--task='visual_qa' \
--json_path "PATH/yollava/yollava-data/yollava-visual-qa.json" \
--num_training_views 1 \
--train_folder "PATH/yollava/yollava-data/train_1view/" \
--validation_folder "PATH/yollava/yollava-data/validation_1view/"
```

---

### Multi-Concept VQA

```bash
python main.py \
--dataset='this-is-my' \
--task='visual_qa_multi_concept' \
--json_path "PATH/this-is-my/this-is-my-visual-qa-multi-concept.json" \
--num_training_views 5 \
--train_folder "PATH/this-is-my/data/multi-concept/train_5views/" \
--validation_folder "PATH/this-is-my/data/multi-concept/validation_5views/"
```

---

### Captioning

```bash
python main.py \
--dataset='myvlm' \
--task='captioning_recall_multi_concept' \
--num_training_views 1 \
--train_folder "PATH/myvlm/train_1view/" \
--validation_folder "PATH/myvlm/validation_1view/"
```

---

### Important Notes

* Ensure `num_training_views` matches your dataset split
* Provide `json_path` for all VQA tasks
* Follow the exact dataset folder structure

---

# Optional: LVLM Layer Selection

An optional analysis notebook is provided:

```
Method/Preliminary Layer Selection/layer_selection_coco_internvl.ipynb
```

The notebook identifies **which model layers best localize the main subject in an image** by analyzing the **top-50 contributing patches per layer**.

The procedure:

1️⃣ Filter COCO images with a single large segmentation mask
2️⃣ Export images and segmentation masks
3️⃣ Rank InternVL3 layers based on IoU with the ground truth mask

The ranking is computed over **249 COCO images**, with the highest scoring layers being:

```
1  → Layer 30
2  → Layer 36
3  → Layer 39
4  → Layer 29
5  → Layer 35
```

These layers are used in the Ego method.

---

# Supported Tasks

| Task                      | Supported Datasets                   |
| ------------------------- | ------------------------------------ |
| `detection`               | MyVLM, Yo'LLaVA, This-Is-My (single) |
| `detection_multi_concept` | RAP, This-Is-My (multi)              |
| `visual_qa`               | Yo'LLaVA, This-Is-My (single)        |
| `visual_qa_multi_concept` | This-Is-My (multi)                   |
| `video_qa`                | This-Is-My                           |
| `captioning_recall`       | MyVLM, This-Is-My (multi)            |

---

## Copyright

Copyright (c) 2026 Toyota Motor Europe. All rights reserved.

Patent pending.

Shield: [![CC BY-NC-SA 4.0][cc-by-nc-sa-shield]][cc-by-nc-sa]

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License][cc-by-nc-sa]. See the LICENSE file for details.

[![CC BY-NC-SA 4.0][cc-by-nc-sa-image]][cc-by-nc-sa]

[cc-by-nc-sa]: http://creativecommons.org/licenses/by-nc-sa/4.0/
[cc-by-nc-sa-image]: https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png
[cc-by-nc-sa-shield]: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg