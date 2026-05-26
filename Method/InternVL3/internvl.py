import os
import math
import torch
import copy
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import logging
from PIL import Image

from transformers import AutoModel, AutoTokenizer
from transformers import AutoConfig

import utils

class InternVL3_14B:
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'
    IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

    def __init__(self, extraction_layers, download_path, model):
        self.download_path = download_path
        self.device = 'cuda'
        # self.top_5_layers = [30, 36, 39, 29, 35]
        self.top_5_layers = extraction_layers

        self.model = model

        self.tokenizer = AutoTokenizer.from_pretrained(
            'OpenGVLab/InternVL3-14B',
            trust_remote_code=True,
            use_fast=True)

        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(InternVL3_14B.IMG_CONTEXT_TOKEN)
        self.model.language_model.generation_config.use_cache = True
        self.model.language_model.generation_config.max_new_tokens = 1024
        self.model.language_model.generation_config.bos_token_id = self.tokenizer.bos_token_id
        self.model.language_model.generation_config.pad_token_id = self.tokenizer.eos_token_id
        self.model.language_model.generation_config.eos_token_id = self.tokenizer.eos_token_id


    @torch.no_grad()
    def get_image_features(self, image_path):
        """
        Extract image features from a single image
        """
        image = utils.load_image(image_path, max_num=12)
        image = copy.deepcopy(image[-1].unsqueeze(0))
        img_tensors = copy.deepcopy(image).to(self.device, dtype=torch.bfloat16)
        image_features = self.model.extract_feature(img_tensors)
        return image_features[0]


    @torch.no_grad()
    def generate(self, image_features, history, sampling=False):
        """
        history: List of (question, answer) tuples.
        Supports 1 images only.
        """
        all_input_features = copy.deepcopy(image_features)

        query, _ = self.get_query(history)
        image_tokens = InternVL3_14B.IMG_START_TOKEN + InternVL3_14B.IMG_CONTEXT_TOKEN * \
            len(image_features) * 1 + InternVL3_14B.IMG_END_TOKEN
        query = query.replace('<image>', image_tokens, 1)
        # Check that no more <image> placeholders are present
        assert "<image>" not in query
        model_inputs = self.tokenizer(query, return_tensors='pt')

        # Tokenize the images having placeholders for image embeddings
        input_ids = model_inputs['input_ids'].to(self.device)
        input_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        B, N, C = input_embeds.shape
        input_ids = input_ids.reshape(B * N)

        query_image_tokens_location = (input_ids == self.model.img_context_token_id)
        # Check that the number of image tokens placeholder matches the number of features to insert
        assert query_image_tokens_location.int().sum() == len(all_input_features)

        input_embeds[query_image_tokens_location.unsqueeze(0)] = all_input_features.reshape(-1, C).to(self.device)
        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.model.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=model_inputs['attention_mask'].to(self.device),
            generation_config=self.model.language_model.generation_config,
            output_attentions=True,
            return_dict_in_generate=True,
            do_sample=sampling
        )
        return outputs, query_image_tokens_location


    @torch.no_grad()
    def extract_subject_features(self, args, image_features, query_image_tokens_location, outputs, response, k=50, skip_special_tokens=True):
        """
        Returns cropped_features (The subject features)
                attn_map_binary (The binary map of selected visual patches)
                visual_token_contributions (The raw attention scores for all visual tokens)
        """
        if args.important_words_selection:
            important_words = set(response.replace('.', ' ').replace(',', ' ').replace('-', ' ').replace('_', ' ').replace(':', ' ').split())
        else:
            important_words = response.split()
        attentions = outputs.attentions
        out = outputs.sequences

        selected = query_image_tokens_location.nonzero(as_tuple=True)[0]
        img_token_start = copy.deepcopy(selected[0])

        visual_token_contributions = torch.zeros(self.model.num_image_token).to(self.device)
        sum_counter = 0
        for token_idx in range(len(attentions)):
            attn = attentions[token_idx]
            attn = [token_idx.to(self.device) for token_idx in attn]
            layerwise_attn = torch.stack(attn)
            avg_attn_all_layers = layerwise_attn[self.top_5_layers]


            avg_attn_all_layers, _ = avg_attn_all_layers.max(dim=0)

            output_token_str = self.tokenizer.decode(out[0][token_idx], skip_special_tokens=skip_special_tokens).strip()

            if not output_token_str:
                continue

            is_part_of_important_word = any(output_token_str in word for word in important_words)
            if not is_part_of_important_word:
                continue

            if token_idx == 0:
                # attn shape: [1, 12, 311, 311]
                # query indices for caption tokens start at V
                attn_avg, _ = avg_attn_all_layers[0].max(dim=0)  # [311, 311]
                contrb = attn_avg[  attentions[0][-1].shape[-1]-1,
                                    img_token_start:img_token_start+self.model.num_image_token]
                visual_token_contributions += contrb
                sum_counter = sum_counter+1
            else:
                # attn shape: [1, 12, 1, 311 + (token_idx)]
                attn_avg, _ = avg_attn_all_layers[0, :, 0, :].max(dim=0)  # [V + token_idx]
                contrb = attn_avg[img_token_start:img_token_start +
                                    self.model.num_image_token]
                visual_token_contributions += contrb
                sum_counter = sum_counter+1
        if sum_counter == 0:
            logging.warning("Could not find any important words in the generated caption. Returning zero attention map.")
            return torch.zeros((0, image_features.shape[-1])), np.zeros((int(self.model.num_image_token**0.5), int(self.model.num_image_token**0.5))), visual_token_contributions
        visual_token_contributions /= sum_counter

        topk_values, _ = torch.topk(visual_token_contributions.view(-1), k)

        threshold = topk_values[-1].float().cpu().numpy()
        attn_map_binary = visual_token_contributions.float().cpu().numpy() >= threshold
        grid_size = int(self.model.num_image_token**0.5)
        attn_map_binary = attn_map_binary.reshape(grid_size, grid_size)

        cropped_features = image_features.reshape([16, 16, -1])[attn_map_binary.astype(bool)]
        return cropped_features.detach().clone(), attn_map_binary, visual_token_contributions


    @torch.no_grad()
    def generate_personalized_answer_for_image(self, image_features, history, obj_list, obj_features, obj_features_cat,  sampling=False):
        """
        Generates answer for an image given the history and the extracted subjects features
        obj_list: List of subjects names
        obj_features: List of tensors of subjects features, **must be the SAME SIZE and order as obj_list** (1 tensor per subject)
        obj_features_cat: Cat of obj_features
        history:    List of (question, answer) tuples.
                    Last tuple must be (some_question, None).
                    First tuple should be (utils.get_first_round_question(), None) for first round OR (utils.get_first_round_question(), some_answer) for second/later rounds.
        Note:       <image> placeholder for subjects features must be present only 1 time in the history.
        """
        # Loading features
        all_features = torch.cat([obj_features_cat, image_features])

        query, template = self.get_query(history)

        # Check that there is exactly one image placeholder per subject + 1 image placeholder for the test image (image_path)
        assert query.count("<image>") == len(obj_list) + 1
        # import pdb; pdb.set_trace()

        # Replace subject's refererence images placeholders of the first round prompt
        for i in range(len(obj_list)):
            image_tokens = self.IMG_START_TOKEN + self.IMG_CONTEXT_TOKEN * (len(obj_features[i])) + self.IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        # Replace image placeholders
        image_tokens = self.IMG_START_TOKEN + self.IMG_CONTEXT_TOKEN * self.model.num_image_token + self.IMG_END_TOKEN
        query = query.replace('<image>', image_tokens, 1)

        # Check that no more <image> placeholders are present
        assert "<image>" not in query

        # Tokenize the images having placeholders for image embeddings
        model_inputs = self.tokenizer(query, return_tensors='pt')
        attention_mask = model_inputs['attention_mask'].to(self.device)
        input_ids = model_inputs['input_ids'].to(self.device)
        input_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        B, N, C = input_embeds.shape
        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.model.img_context_token_id)
        # Check that the number of image tokens placeholder matches the number of features to insert
        assert selected.int().sum() == len(all_features)
        input_embeds[selected.unsqueeze(0)] = all_features.reshape(-1, C).to(self.device)
        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.model.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=self.model.language_model.generation_config,
            do_sample=sampling
        )
        response = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return response.split(template.sep.strip())[0].strip()


    @torch.no_grad()
    def generate_personalized_answer_for_video(self, video_path, nfps, history, obj_list, obj_features, obj_features_cat, sampling=False):
        """
        Generates answer for a video given the history and the extracted subjects features
        history:    List of (question, answer) tuples.
                    Last tuple must be (some_question, None).
                    First tuple should be (utils.get_first_round_question(), None) for first round OR (utils.get_first_round_question(), some_answer) for second/later rounds.
        Note:       <image> placeholder for subjects features must be present only 1 time in the history.
        """

        # Loading features
        pixel_values, _, _, nb_frames = utils.load_video(video_path, nfps=nfps)
        pixel_values = pixel_values.to(self.device)
        video_features = self.model.extract_feature(pixel_values)
        video_features = video_features.reshape([-1, 5120])
        all_features = torch.cat([obj_features_cat.to(self.device), video_features.to(self.device)])

        query, template = self.get_query(history)

        # Check that there is exactly one image placeholder per subject + nb_frames image placeholder for the test video (video_path)
        assert query.count("<image>") == len(obj_list) + nb_frames

        # Replace subject's refererence images placeholders of the first round prompt
        for i in range(len(obj_list)):
            image_tokens = self.IMG_START_TOKEN + self.IMG_CONTEXT_TOKEN * (len(obj_features[i])) * 1 + self.IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        # Replace video images placeholders
        for i in range(nb_frames):
            image_tokens = self.IMG_START_TOKEN + self.IMG_CONTEXT_TOKEN * self.model.num_image_token * 1 + self.IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        # Check that no more <image> placeholders are present
        assert "<image>" not in query

        # Tokenize the images having placeholders for image embeddings
        model_inputs = self.tokenizer(query, return_tensors='pt')
        attention_mask = model_inputs['attention_mask'].to(self.device)
        input_ids = model_inputs['input_ids'].to(self.device)
        input_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        B, N, C = input_embeds.shape
        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.model.img_context_token_id)
        # Check that the number of image tokens placeholder matches the number of features to insert
        assert selected.int().sum() == len(all_features)
        input_embeds[selected.unsqueeze(0)] = all_features.reshape(-1, C).to(self.device)
        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.model.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=self.model.generation_config,
            do_sample=sampling
        )
        response = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return response.split(template.sep.strip())[0].strip()


    def show_extraction_results(self, image_path, attn_map_binary, show=True):
        heatmap_resized = cv2.resize(attn_map_binary.astype(np.int32), (512, 512), interpolation=cv2.INTER_NEAREST)
        image_resized = Image.open(image_path).convert("RGB").resize((512, 512))
        overlay = np.zeros_like(image_resized)
        overlay[heatmap_resized == 1] = [255, 0, 0]

        contours, _ = cv2.findContours(heatmap_resized.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), thickness=2)
        blended = cv2.addWeighted(np.array(image_resized), 1, overlay, 0.8, 0)
        plt.imshow(blended)
        plt.axis('off')

        plt.title(f"Top {((np.sum(attn_map_binary == 1) / self.model.num_image_token) * 100):.2f}% ({np.sum(attn_map_binary == 1)})\n")
        if show:
            plt.show()


    def save_extraction_results_image(self, image_path, attn_map_binary, output_path, show=False):
            """
            Generates the blended image and saves the entire matplotlib figure to a file.
            """
            # Ensure the output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            self.show_extraction_results(image_path, attn_map_binary, show=show)
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
            plt.close()


    def get_query(self, history):
        """
        Prepare the question in the format required by the model 
        History must ba a list of (question, answer) tuples
        """
        #sys.path.append(self.download_path)
        from conversation import get_conv_template
        template = get_conv_template(self.model.template)
        template.system_message = self.model.system_message
        for question, answer in history:
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], answer)
        query = template.get_prompt()
        return query, template


    @staticmethod
    def load_model():
        device_map = InternVL3_14B.split_model()
        model = AutoModel.from_pretrained(
            'OpenGVLab/InternVL3-14B',
            dtype=torch.bfloat16,
            load_in_8bit=False,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
            device_map=device_map).eval()
        return model


    @staticmethod
    def split_model():
        device_map = {}
        world_size = torch.cuda.device_count()
        config = AutoConfig.from_pretrained('OpenGVLab/InternVL3-14B', trust_remote_code=True)
        num_layers = config.llm_config.num_hidden_layers
        # Since the first GPU will be used for ViT, treat it as half a GPU.
        num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
        num_layers_per_gpu = [num_layers_per_gpu] * world_size
        num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
        layer_cnt = 0
        for i, num_layer in enumerate(num_layers_per_gpu):
            for j in range(num_layer):
                device_map[f'language_model.model.layers.{layer_cnt}'] = i
                layer_cnt += 1
        device_map['vision_model'] = 0
        device_map['mlp1'] = 0
        device_map['language_model.model.embed_tokens'] = 0
        device_map['language_model.model.norm'] = 0
        device_map['language_model.model.rotary_emb'] = 0
        device_map['language_model.lm_head'] = 0
        device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

        return device_map
