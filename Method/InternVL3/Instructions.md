# Instructions on How to Run Our Method

## 0. Optional: Layer Selection
Follow `Layer Selection Readme.md` under `Ego_code/Method/Preliminary Layer Selection` to evaluate our LVLM automatic layer selection strategy.

## 1. Install Required Packages
Install the required packages from the `Ego_code/requirements.txt` file:
```bash
pip install -r requirements.txt
```

## 2. Prepare Data
Please follow the instructions in `Ego_code/Data Preparation/Data Preparation.md` to generate our evaluation splits for each dataset. Follow the exact folder structure for each dataset.

## 3. Set API Key
Set your own API key (for VQA tasks) in the `./config.ini` file.

## 4. Run Commands

### Detection Example
```bash
python main.py --dataset='yollava' --task='detection' --num_training_views 5 --train_folder "YOUR PATH/yollava/yollava-data/train_5view/" --validation_folder "YOUR PATH/yollava/yollava-data/validation_5view/"
```

### Multi-Concept Detection Example
```bash
python main.py --dataset='rap' --task='detection_multi_concept' --num_training_views 1 --verbose --train_folder "YOUR PATH/rap/train_1view/" --validation_folder "YOUR PATH/rap/validation_1view/"
```

### VQA Example
```bash
python main.py --dataset='yollava' --task='visual_qa' --json_path "YOUR PATH/yollava/yollava-data/yollava-visual-qa.json" --num_training_views 1 --train_folder "YOUR PATH/yollava/yollava-data/train_1view/" --validation_folder "YOUR PATH/yollava/yollava-data/validation_1view/"
```

### Multi-Concept VQA Example
```bash
python main.py --dataset='this-is-my' --task='detection_multi_concept_multi_concep' --json_path "YOUR PATH/this-is-my/this-is-my-visual-qa-multi-concept.json" --num_training_views 5 --train_folder "YOUR PATH/this-is-my/data/multi-concept/train_5views/" --validation_folder "YOUR PATH/this-is-my/data/multi-concept/validation_5views/"
```

### Captioning Example
```bash
python main.py --dataset='myvlm' --task='captioning_recall_multi_concept' --num_training_views 1 --train_folder "YOUR PATH/myvlm/train_1view/" --validation_folder "YOUR PATH/myvlm/validation_1view/"
```

### Important Notes
- Please make sure the `num_training_views` is matching with your training/validation splits
- Please make sure to include the VQA json path for VQA tasks

## Supported Tasks

- **`detection`**: Supported on MyVLM, Yo'LLaVA and This-is-MY (Single) datasets
- **`detection_multi_concept`**: Supported on This-is-My (Multi) and RAP datasets
- **`visual_qa`**: Supported on Yo'LLaVA and This-is-My (Single) datasets
- **`visual_qa_multi_concept`**: Supported on This-is-My (Multi) dataset
- **`video_qa`**: Supported on This-is-My dataset
- **`captioning_recall`**: Supported on MyVLM and This-is-My (Multi-concept)