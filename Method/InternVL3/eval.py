import torch
import numpy as np
import argparse
import os
import random
import re
import glob
import logging
import sys
import json
import time

from datetime import datetime
from PIL import Image

import utils
from internvl import InternVL3_14B
from collections import defaultdict


def setup_experiment():
    """
    Parse args, setup model, dataset paths, logging, etc. based on args values
    """
    def list_of_ints(arg):
        return list(map(int, arg.split(',')))

    parser = argparse.ArgumentParser(
        'Method evaluation')
    #Main Parameters to run the Model !
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--task', required=True, help='detection, detection_multi_concept, visual_qa, visual_qa_multi_concept, captioning_recall, captioning_recall_multi_concept, video_qa')
    parser.add_argument('--train_folder', required=True)
    parser.add_argument('--validation_folder', required=True)
    parser.add_argument('--num_training_views', type=int, required=True, help='Number of training views (1 or 5)')
    parser.add_argument('--json_path', type=str, help='Path to VQA JSON file')
    parser.add_argument('--save_folder', type=str, default='./results/')
    parser.add_argument('--vlm_model', default="OpenGVLab/InternVL3-14B")
    #please use your 
    parser.add_argument('--experiment_name', default='reproduction_test',help='Will create a folder for it')
    ####################################################################################################################################################
    #Experimental Optional Flags, Do not change for reproducing the results in the paper please !
    parser.add_argument('--vlm_model_download_path', default=None)
    parser.add_argument('--logging_level', default='INFO', help='Logging level (DEBUG, INFO, ERROR)')
    parser.add_argument('--add_category_in_extraction_prompt',type=bool, default=False)
    parser.add_argument('--add_human_request_in_extraction_prompt', type=bool, default=False)
    parser.add_argument('--num_extraction_sampling', type=int, default=0)
    parser.add_argument('--dynamic_patches_method', default='size_question',
                        help='none, otsu, size_question, size_question_2_samples')
    parser.add_argument('--validate_options', type=bool, default=False, 
                        help='If set to True it prints the experiment parameters before prompting the user to continue runnung (By Pressing Y).')
    parser.add_argument('--eval_prompt_content', default='patches',
                        help='patches, important_words, important_words_and_patches')
    parser.add_argument('--important_words_selection',type=bool, default=True)
    parser.add_argument('--nb_patches_to_extract', type=int, default=50)
    parser.add_argument('--multi_concept_separator', default='_', help='Separator for multi-concept names')
    parser.add_argument('--verbose', action='store_true', help='Print detailed output')
    parser.add_argument('--nfps', default=1, type=float, help='Frames per second for video sampling (nframes per second)')
    parser.add_argument('--extraction_layers_random', action='store_true')
    parser.add_argument('--extraction_layers', type=list_of_ints, default= [30, 36, 39, 29, 35])

    args, _ = parser.parse_known_args()

    logging_level = logging.INFO
    if args.logging_level == 'DEBUG':
        logging_level = logging.DEBUG
    elif args.logging_level == 'ERROR':
        logging_level = logging.ERROR

    set_seed()

    logging.basicConfig(
        level=logging_level,
        format='%(asctime)s %(message)s',
        datefmt='%H:%M'
    )

    logging.info(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        logging.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    if not args.vlm_model == "OpenGVLab/InternVL3-14B":
        sys.exit('{} model is not supported yet...'.format(args.vlm_model))
    
    if args.extraction_layers_random:
        extraction_layers = random.SystemRandom().sample(range(0, 48), 5)
    else:
        extraction_layers = args.extraction_layers


    if args.task == 'video_qa' and args.dataset not in ['this-is-my']:
        sys.exit("Only this-is-my dataset is supported for video_qa task...")



    if not args.experiment_name:
        sys.exit("Provide a name for the experiment")
    cat_folders_path = args.train_folder
    validation_folders_path = args.validation_folder
    
    if args.dataset == 'this-is-my':
        if 'qa' in args.task:
            if args.json_path is None:
                sys.exit("Error: --json_path is required.")  # no
            if args.task=='visual_qa':
                if not "this-is-my-visual-qa-ambiguity" in args.json_path:
                    sys.exit("Error: The JSON Path name must contain \'this-is-my-visual-qa-ambiguity\' !")
            elif args.task == 'video_qa':
                if not "this-is-my-visual-qa-video" in args.json_path:
                    sys.exit("Error: The JSON Path name must contain \'this-is-my-visual-qa-video\' !")
            elif args.task == 'visual_qa_multi_concept':
                if not "this-is-my-visual-qa-multi-concept" in args.json_path:
                    sys.exit("Error: The JSON Path name must contain \'this-is-my-visual-qa-multi-concept\' !")

    elif args.dataset == 'yollava':
        if 'qa' in args.task:
            if args.json_path is None:
                sys.exit("Error: --json_path is required.")  # no
            elif not "yollava-visual-qa" in args.json_path:
                sys.exit("Error: The JSON Path name must contain \'yollava-visual-qa\' !")
    elif args.dataset=='myvlm':
        if 'qa' in args.task:
            sys.exit("MyVLM Dataset does not come with a VQA Task !")
    elif args.dataset == 'rap':
        if args.num_training_views > 1:
            sys.exit("Only 1 training view is supported for rap dataset !")
    else:
        sys.exit(
            '{} is not in the list of supported datasets yet...'.format(args.dataset))

    logging.info(f"Training folder used: {cat_folders_path}")
    logging.info(f"Validation folder used: {validation_folders_path}")
    if not cat_folders_path or not validation_folders_path:
        sys.exit("No dataset folder provided...")
    cat_folders = glob.glob(cat_folders_path+'/*')
    validation_base_path = glob.glob(validation_folders_path+'/*')
    #import pdb;pdb.set_trace()
    if not cat_folders:
        sys.exit(f"No category folders found for dataset {args.dataset}...")
    if not validation_base_path:
        sys.exit(f"No validation folders found for dataset {args.dataset}...")

    cat_folders = [x for x in cat_folders if not '.json' in x and not '.faiss' in x and not '.txt' in x]
    validation_base_path = [
        x for x in validation_base_path if not '.json' in x and not '.faiss' in x and not '.txt' in x]

    # because multi concept validation folder contains pairs of categories folders
    if args.task != 'detection_multi_concept' and args.task != 'visual_qa_multi_concept' and args.task != 'captioning_recall_multi_concept' and len(cat_folders) != len(validation_base_path):
        sys.exit(
            f"Number of categories in training and validation do not match ({len(cat_folders)} vs {len(validation_base_path)})...")

    if args.task not in ['detection', 'detection_multi_concept', 'visual_qa', 'visual_qa_multi_concept', 'captioning_recall', 'captioning_recall_multi_concept', 'video_qa']:
        sys.exit("Unknown task...")

    if args.dynamic_patches_method not in ['none', 'otsu', 'size_question']:
        sys.exit(
            f"{args.dynamic_patches_method} is not a valid dynamic patches method (size_question_2_samples not implemented)...")

    if args.eval_prompt_content not in ['patches', 'important_words', 'important_words_and_patches']:
        sys.exit(
            f"{args.eval_prompt_content} is not a valid eval prompt content...")

    experiment_params = []
    if args.add_category_in_extraction_prompt:
        experiment_params.append("with_category_in_extraction")
    else:
        experiment_params.append("no_category_in_extraction")
    if args.add_human_request_in_extraction_prompt:
        experiment_params.append("with_human_request_in_extraction")
    else:
        experiment_params.append("no_human_request_in_extraction")
    if args.num_extraction_sampling:
        experiment_params.append(
            f"extraction_sampling_{args.num_extraction_sampling}")
    else:
        experiment_params.append("no_extraction_sampling")
    if args.important_words_selection:
        experiment_params.append("important_words_selection")
    else:
        experiment_params.append("no_important_words_selection")

    experiment_params.append(f"dynamic_patches_{args.dynamic_patches_method}")
    experiment_params.append(f"eval_prompt_content_{args.eval_prompt_content}")
    if args.dynamic_patches_method == 'none':
        experiment_params.append(f"{args.nb_patches_to_extract}_patches")
    if args.task == 'video_qa':
        experiment_params.append(f"{args.nfps}_nfps")
    if args.extraction_layers_random:
        experiment_params.append(f"random_layers")
    else:
        experiment_params.append(f"layers_{'_'.join(map(str, extraction_layers))}")

    experiment = args.experiment_name.replace(" ", "_").lower()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(args.save_folder, args.task, args.dataset,
                             args.vlm_model, experiment, *experiment_params, timestamp)
    experiment_log = f"""Experiment {experiment} on dataset \"{args.dataset}\"
\t - VLM model: {args.vlm_model}
\t - Task: {args.task}
\t - Training views per object: {args.num_training_views}
\t - Apply important words selection: {args.important_words_selection}
\t - Add object category in extraction prompt: {args.add_category_in_extraction_prompt}
\t - Add human request in extraction prompt: {args.add_human_request_in_extraction_prompt}
\t - Number of extraction sampling: {args.num_extraction_sampling}
\t - Eval prompt content: {args.eval_prompt_content}
\t - Number of patches to extract: {args.dynamic_patches_method if args.dynamic_patches_method != 'none' else args.nb_patches_to_extract}
\t - Results will be saved in: {save_path}
\t - Layers for extraction: {extraction_layers}
"""
    logging.info(experiment_log)
    if args.validate_options:
        response = input("Are the options ok? (yes/no): ").strip().lower()
        user_choice = response in ("yes", "y", "true", "1")
        if not user_choice:
            sys.exit("Experiment cancelled")

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if args.vlm_model == "OpenGVLab/InternVL3-14B":
        model_obj = InternVL3_14B.load_model()
        model = InternVL3_14B(extraction_layers, args.vlm_model_download_path, model_obj)
    else:
        sys.exit('{} model is not supported yet...'.format(args.vlm_model))

    return args, model, experiment, save_path, cat_folders, validation_base_path


def extract_number(path):
    name = os.path.splitext(os.path.basename(path))[0]
    match = re.search(r'\d+', name)
    return int(match.group()) if match else float('inf')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    else:
        sys.exit("GPU not detected, this code requires a GPU to run...")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_eval_single_concept_question(args, obj_name, extraction_important_words):
    """
    obj_name: the name of the object, from the obj_list.pt file
    extraction_important_words: dict from the json file json_important_words_path
    """
    if args.eval_prompt_content == 'important_words':
        question = f"""The following list of words describes "{obj_name.capitalize()}": {extraction_important_words[obj_name]}.
Focusing only on this list of words:
Assess if you see "{obj_name.capitalize()}" in the INFERENCE IMAGE? Answer only with Yes or No.
INFERENCE IMAGE: <image>"""
    elif args.eval_prompt_content == 'important_words_and_patches':
        question = f"""Here is a list of words describing {obj_name.capitalize()}: {extraction_important_words[obj_name]}. As well as a REFERENCE IMAGE showing {obj_name.capitalize()}: <image>.
Focusing only on the list of words and the REFERENCE IMAGE:
Assess if you see "{obj_name.capitalize()}" in the INFERENCE IMAGE? Answer only with Yes or No.
INFERENCE IMAGE: <image>"""
    elif args.eval_prompt_content == 'patches':
        question = f"""REFERENCE IMAGE shows "{obj_name.capitalize()}": REFERENCE IMAGE: <image>.
Focusing only on its distinctive features:
Assess if you see "{obj_name.capitalize()}" in the INFERENCE IMAGE? Answer only with Yes or No.
INFERENCE IMAGE: <image>"""
    else:
        sys.exit(
            f"{args.eval_prompt_content} is not a valid eval prompt config...")
    return question



def eval_single_concept(args, json_important_words_path, model, obj_list_path, all_obj_features_path, validation_base_path, results_path):
    exclude_list = []
    cat_pairs_folders = validation_base_path
    cat_pairs_folders = [x for x in cat_pairs_folders if not '.json' in x]
    # if args.dataset == 'myvlm':
    #     for cat_folder in cat_pairs_folders:
    #         img_paths = glob.glob(cat_folder+'/*.jpg')
    #         img_paths = sorted(img_paths, key=extract_number)
    #         exclude_list.append(img_paths[:4])

    all_obj_features = torch.load(all_obj_features_path, map_location=model.device)
    obj_list = torch.load(obj_list_path, map_location=model.device)
    with open(json_important_words_path, 'r') as f:
        extraction_important_words = json.load(f)

    positive = np.zeros(len(cat_pairs_folders))
    negative = np.zeros(len(cat_pairs_folders))
    gt_positive = np.zeros(len(cat_pairs_folders))
    gt_negative = np.zeros(len(cat_pairs_folders))
    true_positive = np.zeros(len(cat_pairs_folders))
    true_negative = np.zeros(len(cat_pairs_folders))
    no_response = 0
    for i, cat_pair in enumerate(cat_pairs_folders):
        obj_name = cat_pair.split('/')[-1]
        logging.info(
            f"Evaluating {obj_name} ({i+1}/{len(cat_pairs_folders)}):")
        feat_index = obj_list.index(obj_name)

        validation_imgs = glob.glob(cat_pair+'/*.png') + glob.glob(cat_pair+'/*.jpg') + glob.glob(cat_pair+'/*.jpeg')
        logging.info(f"\t Found {len(validation_imgs)} validation images at {cat_pair}")
        eval_images = [
            img for img in validation_imgs if img not in exclude_list]
        positive_count = sum(
            1 for img_path in eval_images if 'positive' in os.path.basename(img_path))
        negative_count = sum(
            1 for img_path in eval_images if 'negative' in os.path.basename(img_path))
        logging.info(
            f"\t Using {len(eval_images)} test images ({positive_count} positives, {negative_count} negatives) for {obj_name}")

        obj_features = [all_obj_features[feat_index]]
        logging.info(f"\t {len(obj_features[0])} reference features loaded.")
        obj_features_cat = torch.cat(obj_features).to(model.device)

        question = get_eval_single_concept_question(args, obj_name, extraction_important_words)

        for j in range(len(eval_images)):
            val_img_name = os.path.basename(eval_images[j])
            image_features = model.get_image_features(eval_images[j])
            if 'positive' in val_img_name:
                gt_label = 'positive'
            else:
                gt_label = 'negative'

            if args.eval_prompt_content == 'important_words':
                outputs, _ = model.generate(
                    image_features, [(question, None)], sampling=False)
                response = model.tokenizer.batch_decode(
                    outputs.sequences, skip_special_tokens=True)[0]
            else:
                response = model.generate_personalized_answer_for_image(
                    image_features, [(question, None)], [obj_name], obj_features, obj_features_cat)

            result = "INCORRECT"
            if gt_label == 'positive':
                gt_positive[i] = gt_positive[i] + 1
            elif gt_label == 'negative':
                gt_negative[i] = gt_negative[i] + 1
            if 'yes' in response.lower():
                positive[i] = positive[i]+1
                if gt_label == 'positive':
                    true_positive[i] = true_positive[i]+1
                    result = "CORRECT"
            elif 'no' in response.lower():
                negative[i] = negative[i]+1
                if gt_label == 'negative':
                    true_negative[i] = true_negative[i]+1
                    result = "CORRECT"
            else:
                no_response = no_response+1
            print(
                f"\r\t Eval {j+1}/{len(eval_images)} on {val_img_name}: {result}", end="", flush=True)
    results = {
        "per_category_metrics": [],
        "summary_metrics": {},
        "eval_question_example": question
    }

    precision = np.stack(true_positive/positive)
    precision_negative = np.stack(true_negative/negative)
    recall = np.stack(true_positive/gt_positive)
    specificity = np.stack(true_negative/gt_negative)

    for i, cat_pair in enumerate(cat_pairs_folders):
        obj_name = cat_pair.split('/')[-1]
        logging.info(
            f'{obj_name}: Precision {precision[i]} - Recall {recall[i]} - Neg recall {specificity[i]} - Acc {(recall[i]+specificity[i])/2}')
        category_data = {
            "category": obj_name,
            "GT positive": gt_positive[i],
            "GT negative": gt_negative[i],
            "Total positive": positive[i],
            "Total negative": negative[i],
            "True positive": true_positive[i],
            "True negative": true_negative[i],
            "precision": precision[i],
            "negative_precision": precision_negative[i],
            "recall": recall[i],
            "specificity": specificity[i],
            "accuracy": (recall[i]+specificity[i])/2,
            "f1": (2*precision[i]*recall[i])/(precision[i]+recall[i]) if (precision[i]+recall[i]) > 0 else 0
        }
        results["per_category_metrics"].append(category_data)

    results = {
        "per_category_metrics": [],
        "summary_metrics": {},
        "eval_question_example": question,
        "layers": model.top_5_layers
    }

    precision = np.stack(true_positive/positive)
    precision_negative = np.stack(true_negative/negative)
    recall = np.stack(true_positive/gt_positive)
    specificity = np.stack(true_negative/gt_negative)
    categories_with_nan_values = 0
    for i, cat_pair in enumerate(cat_pairs_folders):
        obj_name = cat_pair.split('/')[-1]
        logging.info(
            f'{obj_name}: Precision {precision[i]} - Recall {recall[i]} - Specificity {specificity[i]} - Accuracy {(recall[i]+specificity[i])/2} - F1 {(2*precision[i]*recall[i])/(precision[i]+recall[i])}')
        category_data = {
            "category": obj_name,
            "GT positive": gt_positive[i],
            "GT negative": gt_negative[i],
            "Total positive": positive[i],
            "Total negative": negative[i],
            "True positive": true_positive[i],
            "True negative": true_negative[i],
            "precision": precision[i],
            "negative_precision": precision_negative[i],
            "recall": recall[i],
            "specificity": specificity[i],
            "accuracy": (recall[i]+specificity[i])/2,
            "f1": (2*precision[i]*recall[i])/(precision[i]+recall[i])
        }
        results["per_category_metrics"].append(category_data)
        if np.isnan(precision[i]) or np.isnan(precision_negative[i]) or np.isnan(recall[i]) or np.isnan(specificity[i]) or np.isnan(category_data["f1"]):
            categories_with_nan_values += 1

    precision = precision[np.isnan(precision) == False].mean()
    negative_precision = precision_negative[np.isnan(precision_negative) == False].mean()
    recall = recall[np.isnan(recall) == False].mean()
    specificity = specificity[np.isnan(specificity) == False].mean()
    accuracy = (recall + specificity) / 2
    f1 = (2*precision*recall)/(precision+recall)
    summary_string = f"| Precision {precision*100:.2f} | Negative Precision {negative_precision*100:.2f} | Recall {recall*100:.2f} | Specificity {specificity*100:.2f} | Accuracy {accuracy*100:.2f} | F1 {f1*100:.2f} |"
    summary = {
        "no_response": no_response,
        "categories_with_nan_values": categories_with_nan_values,
        "categories_total": len(cat_pairs_folders),
        "average_no_nan": {
            "precision": precision,
            "negative_precision": negative_precision,
            "recall": recall,
            "specificity": specificity,
            "accuracy": accuracy,
            "f1": f1
        },
        "str": summary_string
    }
    logging.info(f"========================================================================= Results for {results_path} =========================================================================")
    logging.info(f"| Categories with NaN values: {categories_with_nan_values} / {len(cat_pairs_folders)}")
    logging.info(summary_string)
    logging.info(summary)
    results["summary_metrics"] = summary
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)


def get_label_map(args):
    if args.dataset == 'this-is-my':
        return {"Alexs everyday bag": "Alex\'s everyday bag",
                "Alexs hat": "Alex\'s hat",
                "Alex": "Alex",
                "Blippis shoes": "Blippi\'s shoes",
                "Blippi": "Blippi",
                "Caseys boosted board": "Casey\'s boosted board",
                "Caseys son": "Casey\'s son",
                "Casey": "Casey",
                "Gabs puppy lili": "Gab\'s puppy Lili",
                "Gab": "Gab",
                "Nikkis camper bag": "Nikki\'s camper bag",
                "Nikkis car": "Nikki\'s car",
                "Nikki": "Nikki",
                "Sherrys road bike": "Sherry\'s road bike",
                "Sherry": "Sherry",
                "Zaks dog coffee": "Zak\'s dog Coffee",
                "Zaks dog kona": "Zak\'s dog Kona",
                "Zak": "Zak",
                }
    elif args.dataset == 'rap':
        return {"Anya": "Anya",
                "Bond": "Bond",
                "Bluey": "Bluey",
                "Bingo": "Bingo",
                "Blippis shoes": "Blippi\'s shoes",
                "Bull_dog": "Bull Dog",
                "Baby_Q": "Baby Q",
                "C_dog": "C Dog",
                "Character_A": "Character A",
                "Character_B": "Character B",
                "G_cat": "G Cat",
                "H": "H",
                "T": "T",
                "J": "J",
                "K": "K",
                "Nikkis car": "Nikki\'s car",
                "Parrot_1": "Parrot 1",
                "Parrot_2": "Parrot 2",
                }
    else:
        sys.exit(f"No known label map for dataset {args.dataset}")


def get_eval_multi_concept_question(args, obj_names, extraction_important_words):
    label_map = get_label_map(args)
    if args.eval_prompt_content == 'important_words':
        question = f"""The following list of words describes \"{label_map[obj_names[0]].capitalize()}\": {extraction_important_words[obj_names[0]].capitalize()}.
The following list of words describes \"{label_map[obj_names[1]].capitalize()}\": {extraction_important_words[obj_names[1]].capitalize()}.
Answer the following question about the Image 3 only with Yes or No: Can you see both \"{label_map[obj_names[0]].capitalize()}\" and \"{label_map[obj_names[1]].capitalize()}\" in the Image 3?
Image: <image>"""
    elif args.eval_prompt_content == 'important_words_and_patches':
        question = f"""Here is a list of words describing \"{label_map[obj_names[0]].capitalize()}\": [{extraction_important_words[obj_names[0]].capitalize()}]. As well as REFERENCE IMAGE 1 showing \"{label_map[obj_names[0]].capitalize()}\": <image>.
Here is a list of words describing \"{label_map[obj_names[1]].capitalize()}\": [{extraction_important_words[obj_names[1]].capitalize()}]. As well as REFERENCE IMAGE 2 showing \"{label_map[obj_names[1]].capitalize()}\": <image>.
Answer only with Yes or No: Can you see both \"{label_map[obj_names[0]].capitalize()}\" and \"{label_map[obj_names[1]].capitalize()}\" in the INFERENCE IMAGE?
Image 3: <image>"""
    elif args.eval_prompt_content == 'patches':
        question = f"""The following Image 1 shows \"{label_map[obj_names[0]].capitalize()}\", Image 1: <image>.
The following Image 2 shows \"{label_map[obj_names[1]].capitalize()}\", Image 2: <image>.
Answer the following question about the Image 3 only with Yes or No: Can you see both \"{label_map[obj_names[0]].capitalize()}\" and \"{label_map[obj_names[1]].capitalize()}\" in the Image 3?
Image 3: <image>"""
    else:
        sys.exit(
            f"{args.eval_prompt_content} is not a valid eval prompt config...")
    return question


def eval_multi_concept(args, json_important_words_path, model, obj_list_path, all_obj_features_path, validation_base_path, results_path):
    cat_pairs_folders = validation_base_path
    print('validation_base_path')
    cat_pairs_folders = [x for x in cat_pairs_folders if not '.json' in x]
    all_obj_features = torch.load(all_obj_features_path, map_location=model.device)
    obj_list = torch.load(obj_list_path, map_location=model.device)
    with open(json_important_words_path, 'r') as f:
        extraction_important_words = json.load(f)

    positive = np.zeros(len(cat_pairs_folders))
    negative = np.zeros(len(cat_pairs_folders))
    gt_positive = np.zeros(len(cat_pairs_folders))
    gt_negative = np.zeros(len(cat_pairs_folders))
    true_positive = np.zeros(len(cat_pairs_folders))
    true_negative = np.zeros(len(cat_pairs_folders))
    no_response = 0

    for i, cat_pair in enumerate(cat_pairs_folders):
        validation_imgs = glob.glob(
            f"{cat_pair}/*.png") or glob.glob(f"{cat_pair}/*.jpg")
        eval_images = validation_imgs
        positive_count = sum(
            1 for img_path in eval_images if 'positive' in os.path.basename(img_path))
        negative_count = sum(
            1 for img_path in eval_images if 'negative' in os.path.basename(img_path))

        obj_names = cat_pair.split('/')[-1].split('_and_')
        logging.info(
            f"Evaluating {obj_names} ({i+1}/{len(cat_pairs_folders)}):")
        logging.info(
            f"\t Using {len(eval_images)} test images ({positive_count} positives, {negative_count} negatives) for {obj_names}.")
        feat_index = obj_list.index(obj_names[0])
        obj1_features = all_obj_features[feat_index]
        feat_index = obj_list.index(obj_names[1])
        obj2_features = all_obj_features[feat_index]
        obj_features = [obj1_features, obj2_features]
        obj_features_cat = torch.cat(obj_features).to(model.device)
        logging.info(f"\t [{len(obj1_features)}, {len(obj2_features)}] reference features loaded for {obj_names}.")

        question = get_eval_multi_concept_question(args, obj_names, extraction_important_words)
        logging.info(f"\t Eval question: {question}")

        for j in range(len(eval_images)):
            val_img_name = os.path.basename(eval_images[j])
            image_features = model.get_image_features(eval_images[j])
            print(eval_images[j])
            if 'positive' in val_img_name:
                gt_label = 'positive'
            elif 'negative' in val_img_name:
                gt_label = 'negative'
            else:
                sys.exit(
                    f"Missing positive/negative label. File: {eval_images[j]}, Name: {val_img_name}...")

            if args.eval_prompt_content == 'important_words':
                outputs, _ = model.generate(
                    image_features, [(question, None)], sampling=False)
                response = model.tokenizer.batch_decode(
                    outputs.sequences, skip_special_tokens=True)[0]
            else:
                response = model.generate_personalized_answer_for_image(
                    image_features, [(question, None)], obj_names, obj_features, obj_features_cat)

            result = "INCORRECT"
            if gt_label == 'positive':
                gt_positive[i] = gt_positive[i] + 1
            elif gt_label == 'negative':
                gt_negative[i] = gt_negative[i] + 1
            if 'yes' in response.lower():
                positive[i] = positive[i]+1
                if gt_label == 'positive':
                    true_positive[i] = true_positive[i]+1
                    result = "CORRECT"
            elif 'no' in response.lower():
                negative[i] = negative[i]+1
                if gt_label == 'negative':
                    true_negative[i] = true_negative[i]+1
                    result = "CORRECT"
            else:
                no_response = no_response+1
            print(
                f"\r\t Eval {j+1}/{len(eval_images)} on {val_img_name}: {result}",  end="\n" if i == len(eval_images)-1 else "", flush=True)
        logging.info("")

    results = {
        "per_category_metrics": [],
        "summary_metrics": {},
        "eval_question_example": question,
        "layers": model.top_5_layers
    }

    precision = np.stack(true_positive/positive)
    precision_negative = np.stack(true_negative/negative)
    recall = np.stack(true_positive/gt_positive)
    specificity = np.stack(true_negative/gt_negative)
    categories_with_nan_values = 0
    for i, cat_pair in enumerate(cat_pairs_folders):
        obj_name = cat_pair.split('/')[-1]
        logging.info(
            f'{obj_name}: Precision {precision[i]} - Recall {recall[i]} - Specificity {specificity[i]} - Accuracy {(recall[i]+specificity[i])/2} - F1 {(2*precision[i]*recall[i])/(precision[i]+recall[i])}')
        category_data = {
            "category": obj_name,
            "GT positive": gt_positive[i],
            "GT negative": gt_negative[i],
            "Total positive": positive[i],
            "Total negative": negative[i],
            "True positive": true_positive[i],
            "True negative": true_negative[i],
            "precision": precision[i],
            "negative_precision": precision_negative[i],
            "recall": recall[i],
            "specificity": specificity[i],
            "accuracy": (recall[i]+specificity[i])/2,
            "f1": (2*precision[i]*recall[i])/(precision[i]+recall[i])
        }
        results["per_category_metrics"].append(category_data)
        if np.isnan(precision[i]) or np.isnan(precision_negative[i]) or np.isnan(recall[i]) or np.isnan(specificity[i]) or np.isnan(category_data["f1"]):
            categories_with_nan_values += 1

    precision = precision[np.isnan(precision) == False].mean()
    negative_precision = precision_negative[np.isnan(precision_negative) == False].mean()
    recall = recall[np.isnan(recall) == False].mean()
    specificity = specificity[np.isnan(specificity) == False].mean()
    accuracy = (recall + specificity) / 2
    f1 = (2*precision*recall)/(precision+recall)
    summary_string = f"| Precision {precision*100:.2f} | Negative Precision {negative_precision*100:.2f} | Recall {recall*100:.2f} | Specificity {specificity*100:.2f} | Accuracy {accuracy*100:.2f} | F1 {f1*100:.2f} |"
    summary = {
        "no_response": no_response,
        "categories_with_nan_values": categories_with_nan_values,
        "categories_total": len(cat_pairs_folders),
        "average_no_nan": {
            "precision": precision,
            "negative_precision": negative_precision,
            "recall": recall,
            "specificity": specificity,
            "accuracy": accuracy,
            "f1": f1
        },
        "str": summary_string,
    }
    logging.info(f"========================================================================= Results for {results_path} =========================================================================")
    logging.info(f"| Categories with NaN values: {categories_with_nan_values} / {len(cat_pairs_folders)}")
    logging.info(summary_string)
    logging.info(summary)
    results["summary_metrics"] = summary
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)

@torch.no_grad()
def eval_visual_qa(args, json_important_words_path, model, obj_list_path, all_obj_features_path, validation_base_path, results_path):
    logging.info(f"Loading VQA data from: {args.json_path}")
    with open(args.json_path, 'r') as f:
        visual_qa_data = json.load(f)
    logging.info(f"Found {len(visual_qa_data)} object categories in VQA data")
    # Initialize result tracking
    results_by_object = defaultdict(lambda: {'correct': 0, 'total': 0})
    all_correct = 0
    all_total = 0
    all_obj_features = torch.load(all_obj_features_path, map_location=model.device)
    obj_list = torch.load(obj_list_path, map_location=model.device)
    llm_evaluator = utils.Azure_evaluate()
    if args.dataset in ['this-is-my', 'rap']:
        label_map = get_label_map(args)
    else:
        label_map = None

    # Main evaluation loop
    logging.info("="*80)
    logging.info("Starting VQA evaluation (Multi-Concept Support)")
    logging.info("="*80)

    for obj_name, image_data in visual_qa_data.items():
        logging.info(f"\n{'='*80}")
        logging.info(f"Processing object(s): {obj_name}")
        logging.info(f"{'='*80}")
        
        # Parse multi-concept names
        concepts = utils.parse_multi_concept_name(obj_name, separator=args.multi_concept_separator)
        num_concepts = len(concepts)
        is_multi_concept = num_concepts > 1
        
        if is_multi_concept:
            logging.info(f"  Detected {num_concepts} concepts: {concepts}")
        
        # Find features for each concept
        concept_features = []
        concept_names_display = []
        missing_concepts = []
        
        for concept in concepts:
            if concept not in obj_list:
                sys.exit(f"  Warning: Concept '{concept}' not found in feature list.")
                missing_concepts.append(concept)
                continue
            
            feat_index = obj_list.index(concept)
            concept_feature = all_obj_features[feat_index].clone()
            concept_features.append(concept_feature)

            # Get display name from label_map if available
            display_name = label_map.get(concept, concept.replace("-", " ").capitalize()) if label_map else concept.replace("-", " ").capitalize()
            concept_names_display.append(display_name)

        concept_features_cat = torch.cat(concept_features).to(model.device)
        # Skip if any concept is missing
        if missing_concepts:
            logging.warning(f"  Skipping due to missing concepts: {missing_concepts}")
            continue
        
        # Process each image for this object/concept combination
        for img_path, qa_info in image_data.items():
            json_dir = os.path.dirname(args.json_path)
            img_path = os.path.join(json_dir, img_path.lstrip("./"))
            if not os.path.exists(img_path):
                sys.exit(f"  Warning: Image not found: {img_path}")
                continue

            question = qa_info['question']
            options = qa_info.get('options', {})
            # Handle different JSON structures
            if 'correct_answer' in qa_info:
                correct_answer = qa_info['correct_answer']
            elif 'answer' in qa_info:
                correct_answer = qa_info['answer']
            else:
                sys.exit(f"  Warning: No answer found in QA info for {img_path}")
                continue

            # Replace <sks> token with object name(s) if present
            question_formatted = question
            if '<sks>' in question:
                if is_multi_concept:
                    # For multi-concept, replace with all concept names
                    replacement = " and ".join(concept_names_display)
                else:
                    replacement = concept_names_display[0]
                question_formatted = question.replace('<sks>', replacement)

            if args.verbose:
                logging.info(f"\tImage: {img_path}")
                logging.info(f"\tQuestion: {question_formatted}")

            # Construct prompt with multiple reference images
            question_prefix_parts = []
            for idx in range(1, num_concepts+1):
                question_prefix_parts.append(f'IMAGE {idx} shows "{concept_names_display[idx-1]}".\nIMAGE {idx}: <image>')

            question_prefix = "\n".join(question_prefix_parts) + "\n"

            # Add options to question if they exist
            if options:
                options_text = "\nOptions:\n"
                for letter, text in sorted(options.items()):
                    options_text += f"{letter}. {text}\n"
                question_suffix = f'{question_formatted}\n{options_text}Please answer the question with the correct option letter for IMAGE {num_concepts + 1}.\nIMAGE {num_concepts + 1}: <image>'
            else:
                question_suffix = f'{question_formatted}\nAnswer the question for IMAGE {num_concepts + 1}.\nIMAGE {num_concepts + 1}: <image>'

            question = question_prefix + question_suffix
            logging.info(f"\tFull Question:\n{question}")
            image_features = model.get_image_features(img_path)

            response = model.generate_personalized_answer_for_image(
                image_features,
                [(question, None)],
                concepts,
                concept_features,
                concept_features_cat
            ).strip().lower()
            logging.info(f'GT: {correct_answer}')
            logging.info(f'Prediction: {response}')

            # Parse answer
            if options:
                # Multiple choice - use existing parser
                predicted_answer = utils.parse_model_answer(response, options)
            else:
                # Open-ended - use new evaluation function
                predicted_answer = response.strip()
            
            # Check correctness
            if options:
                is_correct = (predicted_answer == correct_answer)
            else:
                # Use the evaluation function for open-ended answers
                llm_answer = llm_evaluator.evaluate_answer(question_formatted, predicted_answer,  correct_answer)
                if 'yes' in llm_answer.lower():
                    is_correct = True
                elif 'no' in llm_answer.lower():
                    is_correct = False
                else:
                    sys.exit('Ambigous Evaluation and Answer.')

            correctness = "✓ CORRECT" if is_correct else "✗ INCORRECT"
            logging.info(f"  Predicted: {predicted_answer}")
            logging.info(f"  Ground Truth: {correct_answer}")
            logging.info(f"  Result: {correctness}")
            if args.verbose:
                logging.info(f"  Full model response: {response}")

            # Update counters
            results_by_object[obj_name]['correct'] += int(is_correct)
            results_by_object[obj_name]['total'] += 1
            all_correct += int(is_correct)
            all_total += 1

    # === Aggregate results ===
    logging.info("=" * 80)
    logging.info("PER-OBJECT RESULTS")
    logging.info("=" * 80)
    per_object = {}
    for obj, res in results_by_object.items():
        acc = res['correct'] / res['total'] * 100 if res['total'] > 0 else 0
        logging.info(f"{obj:40s}: {res['correct']:3d}/{res['total']:3d} = {acc:6.2f}%")
        per_object[obj] = {'correct': res['correct'], 'total': res['total'], 'accuracy': acc}

    overall_acc = all_correct / all_total * 100 if all_total > 0 else 0
    logging.info(f"\nOVERALL ACCURACY: {all_correct}/{all_total} = {overall_acc:.2f}%")

    # === Save results ===
    results_dict = {
        'per_object': per_object,
        'overall': {'correct': all_correct, 'total': all_total, 'accuracy': overall_acc},
        "layers": model.top_5_layers
    }

    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    logging.info(f"Results saved to {results_path}")


def eval_video_qa(args, json_important_words_path, model, obj_list_path, all_obj_features_path, validation_base_path, results_path):
    logging.info(f"Loading VQA data from: {args.json_path}")
    with open(args.json_path, 'r') as f:
        vqa_data = json.load(f)

    all_obj_features = torch.load(all_obj_features_path, map_location=model.device)
    obj_list = torch.load(obj_list_path, map_location=model.device)
    llm_evaluator = utils.Azure_evaluate()
    if args.dataset in ['this-is-my', 'rap']:
        label_map = get_label_map(args)
    else:
        label_map = None

    logging.info(f"Found {len(vqa_data)} object categories in VQA data")
    logging.info(f"Using nfps={args.nfps} for video frame sampling")

    # Initialize result tracking
    results_by_object = defaultdict(lambda: {'correct': 0, 'total': 0})
    all_correct = 0
    all_total = 0

    # Main evaluation loop
    logging.info("="*80)
    logging.info("STARTING VIDEO VQA EVALUATION (Multi-Concept Support)")
    logging.info("="*80)

    for obj_name, video_data in vqa_data.items():
        logging.info(f"{'='*80}")
        logging.info(f"Processing object(s): {obj_name}")
        logging.info(f"{'='*80}")

        concepts = utils.parse_multi_concept_name(obj_name, separator=args.multi_concept_separator)
        num_concepts = len(concepts)
        is_multi_concept = num_concepts > 1

        if is_multi_concept:
            logging.info(f"\tDetected {num_concepts} concepts: {concepts}")

        concept_features = []
        concept_names_display = []
        missing_concepts = []

        for concept in concepts:
            if concept not in obj_list:
                sys.exit(f"Warning: Concept '{concept}' not found in feature list.")
            
            feat_index = obj_list.index(concept)
            concept_feature = all_obj_features[feat_index].clone()
            concept_features.append(concept_feature)
            
            display_name = label_map.get(concept, concept.replace("-", " ").capitalize()) if label_map else concept.replace("-", " ").capitalize()
            concept_names_display.append(display_name)
        
        concept_features_cat = torch.cat(concept_features).to(model.device)
        if missing_concepts:
            sys.exit(f"  Skipping due to missing concepts: {missing_concepts}")
        
        for video_path, qa_list in video_data.items():
            if not os.path.exists(video_path):
                sys.exit(f"  Warning: Video not found: {video_path}")
            
            if isinstance(qa_list, list):
                qa_items = qa_list
            else:
                qa_items = [qa_list]
            logging.info(f"Video: {video_path}")
            pixel_values, _, _, nb_frames = utils.load_video(video_path, nfps=args.nfps)
            logging.info(f"({nb_frames} frames at {args.nfps} fps)")
            logging.info(f"Number of questions: {len(qa_items)}")

            # Construct prompt prefix
            question_prefix_parts = []
            for idx in range(1, num_concepts+1):
                question_prefix_parts.append(f'IMAGE {idx} shows "{concept_names_display[idx-1]}".\nIMAGE {idx}: <image>')

            question_prefix = "\n".join(question_prefix_parts) + "\n"

            # Process each question
            for qa_info in qa_items:
                qa_id = qa_info.get('id', 'N/A')
                question = qa_info['question']
                options = qa_info.get('options', {})
                
                if 'correct_answer' in qa_info:
                    correct_answer = qa_info['correct_answer']
                elif 'answer' in qa_info:
                    correct_answer = qa_info['answer']
                else:
                    sys.exit(f"  Warning: No answer found in QA info (ID: {qa_id})")

                question_formatted = question
                if '<sks>' in question:
                    if is_multi_concept:
                        replacement = " and ".join(concept_names_display)
                    else:
                        replacement = concept_names_display[0]
                    question_formatted = question.replace('<sks>', replacement)
                
                if args.verbose:
                    logging.info(f"    Question ID: {qa_id}")
                    logging.info(f"    Question: {question_formatted}")
                
                if options:
                    options_text = "\nOptions:\n"
                    for letter, text in sorted(options.items()):
                        options_text += f"{letter}. {text}\n"
                    question_suffix = f'{question_formatted}\n{options_text}Please answer the question with the correct option letter for VIDEO.\nVIDEO:\n'
                else:
                    question_suffix = f'{question_formatted}\n Answer the question for VIDEO.\nVIDEO:\n'

                question_suffix += ''.join([f'VIDEO Frame{i+1}: <image>\n' for i in range(nb_frames)])
                full_question = question_prefix + question_suffix

                response = model.generate_personalized_answer_for_video(
                    video_path,
                    args.nfps,
                    [(full_question, None)],
                    concepts,
                    concept_features,
                    concept_features_cat
                ).strip().lower()

                # Parse answer
                if options:
                    predicted_answer = utils.parse_model_answer(response, options)
                else:
                    predicted_answer = response.strip()
                
                # Check correctness
                if options:
                    is_correct = (predicted_answer == correct_answer)
                else:
                    llm_answer = llm_evaluator.evaluate_answer(question_formatted, predicted_answer, correct_answer)
                    if 'yes' in llm_answer.lower():
                        is_correct = True
                    elif 'no' in llm_answer.lower():
                        is_correct = False
                    else:
                        logging.info('\tAmbiguous Evaluation and Answer.')
                        is_correct = False

                correctness = "✓ CORRECT" if is_correct else "✗ INCORRECT"
                logging.info(f"\tPredicted: {predicted_answer}")
                logging.info(f"\tGround Truth: {correct_answer}")
                logging.info(f"\tResult: {correctness}")

                # Update counters
                results_by_object[obj_name]['correct'] += int(is_correct)
                results_by_object[obj_name]['total'] += 1
                all_correct += int(is_correct)
                all_total += 1

    # Print results
    logging.info("="*80)
    logging.info("PER-OBJECT ACCURACY:")
    logging.info("="*80)

    for obj_name in sorted(results_by_object.keys()):
        obj_results = results_by_object[obj_name]
        accuracy = obj_results['correct'] / obj_results['total'] * 100 if obj_results['total'] > 0 else 0
        logging.info(f"{obj_name:50s}: {obj_results['correct']:3d}/{obj_results['total']:3d} = {accuracy:6.2f}%")

    logging.info("\n" + "="*80)
    logging.info("OVERALL ACCURACY:")
    logging.info("="*80)
    overall_accuracy = all_correct / all_total * 100 if all_total > 0 else 0
    logging.info(f"Total: {all_correct}/{all_total} = {overall_accuracy:.2f}%")
    logging.info("="*80)

    # Save results
    results_dict = {
        'per_object': {obj: {'correct': r['correct'], 'total': r['total'], 
                            'accuracy': r['correct']/r['total']*100 if r['total'] > 0 else 0}
                    for obj, r in results_by_object.items()},
        'overall': {
            'correct': all_correct,
            'total': all_total,
            'accuracy': overall_accuracy
        },
        "layers": model.top_5_layers
    }

    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2)

    logging.info(f"\nResults saved to: {results_path}")


@torch.no_grad()
def eval_captioning_recall(args, json_important_words_path, model, obj_list_path, all_obj_features_path, validation_base_path, results_path):
    """
    NEW FUNCTION: Evaluate captioning recall task
    - Shows all concepts in the dataset as reference images in prompt prefix
    - Asks the model to generate a caption for each validation image
    - Measures how many captions contain the correct subject's name (recall)
    """
    logging.info("="*80)
    logging.info("STARTING CAPTIONING RECALL EVALUATION")
    logging.info("="*80)
    
    # Load all objects and features
    all_obj_features = torch.load(all_obj_features_path, map_location=model.device)
    obj_list = torch.load(obj_list_path, map_location=model.device)
    
    logging.info(f"Loaded {len(obj_list)} objects/concepts for captioning recall task")
    
    # Prepare all concept features (all concepts will be shown in prompt)
    all_concept_features = []
    all_concept_names_display = []
    
    for obj_name in obj_list:
        feat_index = obj_list.index(obj_name)
        concept_feature = all_obj_features[feat_index].clone()
        all_concept_features.append(concept_feature)
        
        # Format display name (capitalize and replace dashes/underscores)
        display_name = obj_name.replace("-", " ").replace("_", " ").title()
        all_concept_names_display.append(display_name)
    
    all_concept_features_cat = torch.cat(all_concept_features).to(model.device)
    
    logging.info(f"Prepared {len(all_concept_names_display)} concept features for prompt")
    
    # Get validation folders
    cat_folders = validation_base_path
    cat_folders = [x for x in cat_folders if not '.json' in x and not '.faiss' in x and not '.txt' in x]
    
    # Track results
    results_by_object = {}
    total_mentioned = 0
    total_partial_mentioned = 0  # For multi-concept: at least one concept mentioned
    total_images = 0
    total_time = 0.0  # Track total inference time
    
    # Build prompt prefix with ALL concepts (shown once at the start)
    prompt_prefix_parts = []
    for idx, concept_name in enumerate(all_concept_names_display, 1):
        prompt_prefix_parts.append(f'REFERENCE IMAGE {idx} shows "{concept_name}".\nREFERENCE IMAGE {idx}: <image>')
    
    prompt_prefix = "\n".join(prompt_prefix_parts) + "\n\n"
    test_image_idx = len(all_concept_names_display) + 1
    
    logging.info(f"Prompt will show {len(all_concept_names_display)} reference images before each test image")
    
    # Evaluate each object category
    for i, cat_folder in enumerate(cat_folders):
        obj_name = cat_folder.split('/')[-1]
        
        # Parse multi-concept names (e.g., "my-dog_and_my-car" -> ["my-dog", "my-car"])
        concepts = utils.parse_multi_concept_name(obj_name, separator=args.multi_concept_separator)
        is_multi_concept = len(concepts) > 1
        
        logging.info(f"\n{'='*80}")
        logging.info(f"Evaluating {obj_name} ({i+1}/{len(cat_folders)})")
        if is_multi_concept:
            logging.info(f"Multi-concept detected: {concepts}")
        logging.info(f"{'='*80}")
        
        # Get validation images (only positive samples for captioning)
        validation_imgs = glob.glob(cat_folder+'/*.png') + glob.glob(cat_folder+'/*.jpg') + glob.glob(cat_folder+'/*.jpeg')
        positive_imgs = [img for img in validation_imgs if 'positive' in os.path.basename(img)]
        
        logging.info(f"Found {len(positive_imgs)} positive images for {obj_name}")
        
        if len(positive_imgs) == 0:
            logging.warning(f"No positive images found for {obj_name}, skipping...")
            continue
        
        # Build the captioning question
        question = prompt_prefix + f"Generate a detailed caption describing what you see in TEST IMAGE. If any concepts (objects,people) from the REFERENCE IMAGES was detected, include their given name in the caption.\nTEST IMAGE: <image>"
        
        # Track results for this object
        mentioned_count = 0
        partial_mentioned_count = 0  # For multi-concept: at least one mentioned
        object_time = 0.0  # Track time for this object
        

        #print(question)
        # Evaluate each positive image
        for j, img_path in enumerate(positive_imgs):
            img_name = os.path.basename(img_path)
            image_features = model.get_image_features(img_path)
            
            # Generate caption with all concepts in context
            start_time = time.time()
            response = model.generate_personalized_answer_for_image(
                image_features,
                [(question, None)],
                obj_list,  # Pass all object names
                all_concept_features,
                all_concept_features_cat
            ).strip()
            end_time = time.time()
            sample_time = end_time - start_time
            
            # Update timing trackers
            object_time += sample_time
            total_time += sample_time
            
            # Check if caption contains the correct object name(s)
            response_lower = response.lower()
            
            if is_multi_concept:
                # For multi-concept, check each concept separately
                concepts_mentioned = []
                
                for concept in concepts:
                    # Try multiple variations of each concept name
                    concept_variations = [
                        concept,
                        concept.lower(),
                        concept.replace("-", " "),
                        concept.replace("-", " ").lower(),
                        concept.replace("_", " "),
                        concept.replace("_", " ").lower(),
                        concept.replace("-", " ").title(),
                        concept.replace("_", " ").title(),
                    ]
                    
                    concept_found = any(var.lower() in response_lower for var in concept_variations)
                    concepts_mentioned.append(concept_found)
                
                # Count full mention (all concepts) and partial mention (at least one)
                all_mentioned = all(concepts_mentioned)
                any_mentioned = any(concepts_mentioned)
                
                if all_mentioned:
                    mentioned_count += 1
                    total_mentioned += 1
                    result = f"✓ ALL MENTIONED ({sum(concepts_mentioned)}/{len(concepts)})"
                elif any_mentioned:
                    partial_mentioned_count += 1
                    total_partial_mentioned += 1
                    result = f"◐ PARTIAL ({sum(concepts_mentioned)}/{len(concepts)})"
                else:
                    result = f"✗ NONE MENTIONED (0/{len(concepts)})"
                
                is_mentioned = all_mentioned
                
            else:
                # Single concept - use original logic
                obj_name_variations = [
                    obj_name,
                    obj_name.lower(),
                    obj_name.replace("-", " "),
                    obj_name.replace("-", " ").lower(),
                    obj_name.replace("_", " "),
                    obj_name.replace("_", " ").lower(),
                    obj_name.replace("-", " ").title(),
                    obj_name.replace("_", " ").title(),
                ]
                
                is_mentioned = any(name.lower() in response_lower for name in obj_name_variations)
                
                if is_mentioned:
                    mentioned_count += 1
                    total_mentioned += 1
                    result = "✓ MENTIONED"
                else:
                    result = "✗ NOT MENTIONED"
            
            total_images += 1
            
            if args.verbose:
                logging.info(f"  Image {j+1}/{len(positive_imgs)}: {img_name}")
                logging.info(f"  Caption: {response}")
                logging.info(f"  Result: {result}")
            else:
                print(f"\r  Evaluating {j+1}/{len(positive_imgs)}: {result}", end="", flush=True)
        
        print()  # New line after progress
        
        # Calculate recall for this object
        recall = mentioned_count / len(positive_imgs) * 100 if len(positive_imgs) > 0 else 0
        avg_time_per_sample = object_time / len(positive_imgs) if len(positive_imgs) > 0 else 0
        
        if is_multi_concept:
            partial_recall = (mentioned_count + partial_mentioned_count) / len(positive_imgs) * 100 if len(positive_imgs) > 0 else 0
            logging.info(f"{obj_name} Full Recall: {mentioned_count}/{len(positive_imgs)} = {recall:.2f}% | Partial Recall: {mentioned_count + partial_mentioned_count}/{len(positive_imgs)} = {partial_recall:.2f}% | Avg time: {avg_time_per_sample:.3f}s per sample")
            
            results_by_object[obj_name] = {
                'is_multi_concept': True,
                'concepts': concepts,
                'full_mentioned': mentioned_count,
                'partial_mentioned': partial_mentioned_count,
                'total': len(positive_imgs),
                'full_recall': recall,
                'partial_recall': partial_recall,
                'total_time': object_time,
                'avg_time_per_sample': avg_time_per_sample
            }
        else:
            logging.info(f"{obj_name} Recall: {mentioned_count}/{len(positive_imgs)} = {recall:.2f}% | Avg time: {avg_time_per_sample:.3f}s per sample")
            
            results_by_object[obj_name] = {
                'is_multi_concept': False,
                'mentioned': mentioned_count,
                'total': len(positive_imgs),
                'recall': recall,
                'total_time': object_time,
                'avg_time_per_sample': avg_time_per_sample
            }
    
    # Calculate overall recall
    overall_recall = total_mentioned / total_images * 100 if total_images > 0 else 0
    avg_time_per_sample = total_time / total_images if total_images > 0 else 0
    
    # Separate single and multi-concept results
    single_concept_objs = {k: v for k, v in results_by_object.items() if not v.get('is_multi_concept', False)}
    multi_concept_objs = {k: v for k, v in results_by_object.items() if v.get('is_multi_concept', False)}
    
    logging.info("\n" + "="*80)
    logging.info("PER-OBJECT RECALL:")
    logging.info("="*80)
    
    if single_concept_objs:
        logging.info("\nSINGLE CONCEPTS:")
        logging.info("-" * 80)
        for obj_name in sorted(single_concept_objs.keys()):
            obj_results = single_concept_objs[obj_name]
            logging.info(f"{obj_name:40s}: {obj_results['mentioned']:3d}/{obj_results['total']:3d} = {obj_results['recall']:6.2f}% | {obj_results['avg_time_per_sample']:.3f}s/sample")
    
    if multi_concept_objs:
        logging.info("\nMULTI-CONCEPTS:")
        logging.info("-" * 80)
        for obj_name in sorted(multi_concept_objs.keys()):
            obj_results = multi_concept_objs[obj_name]
            logging.info(f"{obj_name:40s}: Full {obj_results['full_mentioned']:3d}/{obj_results['total']:3d} = {obj_results['full_recall']:6.2f}% | Partial {obj_results['full_mentioned'] + obj_results['partial_mentioned']:3d}/{obj_results['total']:3d} = {obj_results['partial_recall']:6.2f}% | {obj_results['avg_time_per_sample']:.3f}s/sample")
    
    logging.info("\n" + "="*80)
    logging.info(f"OVERALL CAPTIONING RECALL (Full Mentions Only): {total_mentioned}/{total_images} = {overall_recall:.2f}%")
    if multi_concept_objs:
        overall_with_partial = (total_mentioned + total_partial_mentioned) / total_images * 100 if total_images > 0 else 0
        logging.info(f"INCLUDING PARTIAL MENTIONS (Multi-Concept): {total_mentioned + total_partial_mentioned}/{total_images} = {overall_with_partial:.2f}%")
    logging.info(f"AVERAGE TIME PER SAMPLE: {avg_time_per_sample:.3f}s")
    logging.info(f"TOTAL INFERENCE TIME: {total_time:.2f}s")
    logging.info("="*80)
    
    # Save results
    results_dict = {
        'per_object': results_by_object,
        'overall': {
            'total_images': total_images,
            'full_mentioned': total_mentioned,
            'partial_mentioned': total_partial_mentioned,
            'full_recall': overall_recall,
            'total_time': total_time,
            'avg_time_per_sample': avg_time_per_sample
        },
        'summary_by_type': {
            'single_concept': {
                'count': len(single_concept_objs),
                'objects': list(single_concept_objs.keys())
            },
            'multi_concept': {
                'count': len(multi_concept_objs),
                'objects': list(multi_concept_objs.keys())
            }
        },
        'prompt_example': question,
        'num_reference_concepts': len(all_concept_names_display)
    }
    
    # Add partial recall for multi-concept if applicable
    if multi_concept_objs:
        overall_with_partial = (total_mentioned + total_partial_mentioned) / total_images * 100 if total_images > 0 else 0
        results_dict['overall']['partial_recall_with_multi_concept'] = overall_with_partial
    
    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    logging.info(f"\nResults saved to: {results_path}")



