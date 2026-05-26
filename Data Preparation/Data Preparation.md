# Reproducing Experiment Results

To reproduce our results, begin by generating the fixed data splits used in our experiments.

## Dataset Preparation

### 1. Download Datasets

Download the following required datasets:
- **myvlm** https://github.com/snap-research/MyVLM (Google Drive Link)
- **yollava** https://github.com/WisconsinAIVision/YoLLaVA (with git lfs)
- **RAP** multi-concept dataset is attached to the supplementay materials and is ready to use.
- **this-is-my** Dataset could not be attached due to supplementary material's size limits. We obtained this dataset by contacting the authors of the paper "Personalization Toolkit: Training Free Personalization of Large Vision Language Models".

For **this-is-my** video QA, download the original evaluation segments from:
- https://github.com/danielchyeh/this-is-my/tree/main

**Note:** Multi-concept sets require no data preparation and are ready to use. However, follow the instructions below to prepare the data for single-concept tasks.

---

### 2. Extract Predefined Splits

Run `prepare_data.py` to generate fixed training and evaluation splits. Configure the script with these parameters:

- **`train_src_path`**: Path to the dataset's original training split  
  *(For myvlm, use the `data` directory)*
  
- **`val_src_path`**: Path to the original validation split  
  *(Also the `data` directory for myvlm)*
  
- **`json_split_path`**: Use the corresponding JSON file provided for each dataset (Included in Ego_code/Data Preparation/Data splits jsons)

- **`view_param`**: Choose from `{1, 5}` and ensure it matches the JSON split  
  *(e.g., use `1` for `myvlm_1view_split.json`)*

**Note:** For yollava and this-is-my, the generated validation splits for 1 and 5 views will be identical since these datasets come with a "separate" validation split and unlike MyVLM, number of the reference views does not affect the validation split size.

---

### 3. Output Format

After running the script, each concept will include:

- A training split with `view_param` images
- A validation split containing all dataset images for each concept, with filenames marked `_positive` or `_negative` based on concept relevance

All images are automatically resized to **448×448**.

**Important:** 
- Split generation may take a while to complete

---

## Folder Structures for Each Dataset
- Keep the following folder structure for each dataset to ensure a smooth run for different tasks:

### Yo'LLaVA
```
├── yollava_1view_split.json (provided)
├── yollava_5views_split.json (provided)
└── yollava-data/
    ├── yollava-visual-qa.json (necessary for VQA validation)
    ├── train/ (downloaded from original GitHub)
    ├── train_1view/ (generated with script prepare_data.py)
    ├── train_5view/ (generated with script prepare_data.py)
    ├── validation/ (downloaded from original GitHub)
    ├── validation_1view/ (generated with script prepare_data.py)
    └── validation_5view/ (generated with script prepare_data.py)
```

### MyVLM
```
├── myvlm_1view_split.json (provided in data_splits_jsons folder)
├── myvlm_5views_split.json (provided in data_splits_jsons folder)
├── data/ (downloaded from original GitHub page)
├── train_1view/ (generated with script prepare_data.py)
├── train_5view/ (generated with script prepare_data.py)
├── validation_1view/ (generated with script prepare_data.py)
└── validation_5view/ (generated with script prepare_data.py)
```

### RAP
```
├── train_1view/ (provided with the supplementary material)
└── validation_1view/ (provided with the supplementary material)

```
### This-is-My
```
├── this-is-my_1view_split.json (provided in data_splits_jsons folder)
├── this-is-my_5views_split.json (provided in data_splits_jsons folder)
├── data/ (Ask For the original dataset splits)
    ├── train/
│   ├── train_1view/ (generated with script prepare_data.py)
│   ├── train_5views/ (generated with script prepare_data.py)
│   ├── validation/
│   ├── validation_1view/ (generated with script prepare_data.py)
│   └── validation_5views/ (generated with script prepare_data.py)
    ├── multi-concept/ (Ask For the original dataset splits)
    │   ├── train_1view/
    │   ├── train_5views/
    │   ├── validation/ 
    │   ├── validation_1view/
    │   └── validation_5views/
├── this-is-my-visual-qa-multi-concept.json (provided in vqa_jsons folder)
├── this-is-my-visual-qa-video.json (provided in vqa_jsons folder)
└── eval_segments/ (video segments from https://github.com/danielchyeh/this-is-my/tree/main)
```
