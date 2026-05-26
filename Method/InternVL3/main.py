"""
Extraction of features on dataset and evaluation
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"
import torch
import json
import glob
import logging
import re
import glob
import logging
import sys

from pathlib import Path
from skimage.filters import threshold_otsu

import eval
import utils

args, model, experiment, save_path, cat_folders, validation_base_path = eval.setup_experiment()

logging.info(f"Starting features extraction for {experiment}...")
if args.important_words_selection:
    extraction_question = utils.get_extraction_question(
        human_prompt=args.add_human_request_in_extraction_prompt, category=args.add_category_in_extraction_prompt)
else:
    extraction_question = "<image>\nDescribe only the appearance of the main subject in the image in one sentence. Do not mention anything about the background or other objects in the image."
object_size_question = utils.get_size_estimation_question(
    args.add_human_request_in_extraction_prompt, args.add_category_in_extraction_prompt)
logging.info(f"Extraction question: [{extraction_question}]")
logging.info(f"Object size question: [{object_size_question}]")
all_obj_features = []
obj_list = []
extraction_results = []
extraction_important_words = {}
# cat == category == subject
for cat_idx in range(len(cat_folders)):
    #import pdb;pdb.set_trace()
    cat_folder = cat_folders[cat_idx]
    img_paths = glob.glob(
        cat_folder+'/*.png') + glob.glob(cat_folder+'/*.jpg') + glob.glob(cat_folder+'/*.jpeg')
    obj_features = []
    obj_important_words = ""
    if args.dataset == 'yollava':
        obj_name = cat_folder.split('/')[-1]
    else:
        obj_name = cat_folder.split('/')[-1].rsplit("-", 1)[0]
        obj_category = cat_folder.split('/')[-1].split('-')[-1]
    obj_list.append(obj_name)
    current_extraction_question = extraction_question
    if args.add_category_in_extraction_prompt:
        current_extraction_question = extraction_question.format(obj_category)
        logging.info(
            f"Processing ({cat_idx+1}/{len(cat_folders)}) {obj_name} as a {obj_category}...")
    else:
        logging.info(
            f"Processing ({cat_idx+1}/{len(cat_folders)}) {obj_name}...")

    cat_results = []
    # print(img_paths)
    # print(cat_folder+'/*.png')
    # print(glob.glob(
    #     cat_folder+'/*.png'))
    # print( glob.glob(cat_folder+'/*.jpg'))
    #import pdb;pdb.set_trace()
    for i in range(len(img_paths)):
        image_path = img_paths[i]
        image_features = model.get_image_features(image_path)
        # Features generation
        if args.num_extraction_sampling > 0:
            attention_maps = []
            for j in range(args.num_extraction_sampling):
                print(
                    f"\r\t Extraction on image {i+1}/{len(img_paths)} (sample {j+1}/{args.num_extraction_sampling})", end="\n" if i == len(img_paths)-1 else "", flush=True)
                outputs, query_image_tokens_location = model.generate(
                    image_features, [(current_extraction_question, None)], sampling=True)
                response = model.tokenizer.batch_decode(
                    outputs.sequences, skip_special_tokens=True)[0]
                obj_important_words += response.replace('.', '').strip() + ", "
                _, _, visual_token_contributions = model.extract_subject_features(
                    args, image_features, query_image_tokens_location, outputs, response, k=args.nb_patches_to_extract)
                attention_maps.append(visual_token_contributions)
            attention_maps_tensor = torch.stack(attention_maps, dim=0)
            summed_attention = attention_maps_tensor.sum(dim=0)
        else:
            print(
                f"\r\t Extraction on image {i+1}/{len(img_paths)}", end="\n" if i == len(img_paths)-1 else "", flush=True)
            outputs, query_image_tokens_location = model.generate(
                image_features, [(current_extraction_question, None)], sampling=False)
            response = model.tokenizer.batch_decode(
                outputs.sequences, skip_special_tokens=True)[0]
            selected_features, attention_map_binary, visual_token_contributions = model.extract_subject_features(
                args, image_features, query_image_tokens_location, outputs, response, k=args.nb_patches_to_extract)
            summed_attention = visual_token_contributions
            obj_important_words += response.replace('.', '').strip() + ", "

        # Features selection
        if args.dynamic_patches_method == 'otsu':
            attention_numpy = summed_attention.cpu().numpy()
            otsu_thresh = threshold_otsu(attention_numpy)
            binary_mask = attention_numpy >= otsu_thresh
            grid_size = int(model.model.num_image_token ** 0.5)
            binary_mask = binary_mask.reshape(grid_size, grid_size)

            selected_features = image_features.reshape(
                [16, 16, -1])[binary_mask.astype(bool)]
            obj_features.extend(selected_features.detach().clone())

        elif args.dynamic_patches_method == 'size_question':
            max_patches_to_extract = args.nb_patches_to_extract
            current_object_size_question = object_size_question
            if args.add_category_in_extraction_prompt:
                current_object_size_question = object_size_question.format(
                    obj_category)
            outputs, query_image_tokens_location = model.generate(
                image_features, [(current_object_size_question, None)], sampling=False)
            object_size_response = model.tokenizer.batch_decode(
                outputs.sequences, skip_special_tokens=True)[0]
            object_size = int(re.search(r'(\d+)', object_size_response).group(1)
                              ) if re.search(r'(\d+)', object_size_response) else 0
            number_of_patches_to_extract = min(max_patches_to_extract, int(
                object_size / 100 * model.model.num_image_token))
            if number_of_patches_to_extract == 0:
                number_of_patches_to_extract = max_patches_to_extract

            attention_numpy = summed_attention.cpu().numpy()
            topk_values, _ = torch.topk(
                summed_attention.view(-1), number_of_patches_to_extract)
            threshold = topk_values[-1].float().cpu().numpy()
            binary_mask = attention_numpy >= threshold
            grid_size = int(model.model.num_image_token ** 0.5)
            binary_mask = binary_mask.reshape(grid_size, grid_size)

            selected_features = image_features.reshape(
                [16, 16, -1])[binary_mask.astype(bool)]
            obj_features.extend(selected_features.detach().clone())

        else:
            topk_values, _ = torch.topk(
                summed_attention.view(-1), args.nb_patches_to_extract)
            threshold = topk_values[-1].float().cpu().numpy()
            binary_mask = summed_attention.float().cpu().numpy() >= threshold
            grid_size = int(model.model.num_image_token**0.5)
            binary_mask = binary_mask.reshape(grid_size, grid_size)

            selected_features = image_features.reshape(
                [16, 16, -1])[binary_mask.astype(bool)]
            obj_features.extend(selected_features.detach().clone())

        result_image_name = f"{Path(image_path).parent.stem}_{Path(image_path).stem}"
        result_image_path = os.path.join(save_path, result_image_name)
        model.save_extraction_results_image(
            image_path, binary_mask, result_image_path)

        result_dict = {
            "source_image": image_path,
            "result_image": result_image_path,
            "generated_response_last_sample": response,
            "selected_patches": int(binary_mask.sum())
        }
        if args.dynamic_patches_method == 'size_question':
            result_dict["object_size_response"] = object_size_response
        cat_results.append(result_dict)
    logging.info("")
    extraction_results.append({obj_name: {"Object extraction results": cat_results,
                              "Extraction question": extraction_question, "Object size question": object_size_question}})
    obj_features = torch.stack(obj_features)
    all_obj_features.append(obj_features)

    words = [w.strip() for w in obj_important_words.split(",")]
    seen = set()
    unique_words = []
    for w in words:
        if w not in seen:
            seen.add(w)
            unique_words.append(w)
    obj_important_words = ", ".join(unique_words)
    obj_important_words = obj_important_words.rstrip(", ")
    extraction_important_words[obj_name] = obj_important_words
    logging.info(f"\t Important words for {obj_name}: {obj_important_words}")

torch.save(all_obj_features, save_path + '/all_obj_features.pt')
torch.save(obj_list, save_path + '/obj_list.pt')

json_save_path = os.path.join(save_path, 'extraction_results.json')
with open(json_save_path, 'w') as f:
    json.dump(extraction_results, f, indent=4)
logging.info(f"Extraction results saved in folder {save_path}")

json_important_words_path = os.path.join(
    save_path, 'extraction_important_words.json')
with open(json_important_words_path, 'w') as f:
    json.dump(extraction_important_words, f, indent=4)

logging.info(f"Evaluation for {experiment}")
if args.task == 'detection':
    eval.eval_single_concept(args, json_important_words_path, model, save_path + '/obj_list.pt',
                          save_path + '/all_obj_features.pt', validation_base_path, save_path + '/eval_results.json')
elif args.task == 'detection_multi_concept':
    eval.eval_multi_concept(args, json_important_words_path, model, save_path + '/obj_list.pt',
                          save_path + '/all_obj_features.pt', validation_base_path, save_path + '/eval_results.json')
elif args.task == 'visual_qa' or args.task == 'visual_qa_multi_concept':
    eval.eval_visual_qa(args, json_important_words_path, model, save_path + '/obj_list.pt',
                  save_path + '/all_obj_features.pt', validation_base_path, save_path + '/eval_results.json')
elif args.task == 'video_qa':
    eval.eval_video_qa(args, json_important_words_path, model, save_path + '/obj_list.pt',
                  save_path + '/all_obj_features.pt', validation_base_path, save_path + '/eval_results.json')
elif args.task == 'captioning_recall' or args.task=='captioning_recall_multi_concept':
    eval.eval_captioning_recall(args, json_important_words_path, model, save_path + '/obj_list.pt', 
                           save_path + '/all_obj_features.pt', validation_base_path, save_path + '/eval_results.json')
logging.info("Evaluation completed.")

