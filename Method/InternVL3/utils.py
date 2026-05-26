import torch
import numpy as np
import torchvision.transforms as T
import copy
import toml
import os
import logging

from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from decord import VideoReader, cpu
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage


def parse_model_answer(response, options):
    """
    Parse model response to extract the answer.
    Check if response contains option letters (A, B, C, D) or option text.
    """
    response_lower = response.lower()

    for letter, text in options.items():
        if f"answer: {letter.lower()}" in response_lower or \
           f"answer {letter.lower()}" in response_lower or \
           f"({letter.lower()})" in response_lower or \
           f"{letter.lower()})" in response_lower or \
           f"option {letter.lower()}" in response_lower:
            return letter

    for letter, text in options.items():
        if text.lower() in response_lower:
            return letter

    for letter in options.keys():
        import re
        if re.search(rf'\b{letter}\b', response, re.IGNORECASE):
            return letter
    
    return None


def parse_multi_concept_name(obj_name, separator='_'):
    """
    Parse multi-concept name into individual concepts.
    
    Args:
        obj_name (str): Combined object name (e.g., "Casey_Caseys boosted board")
        separator (str): Separator used to combine concepts
    
    Returns:
        list: List of individual concept names
    """
    # Split by separator
    concepts = obj_name.split(separator)
    return concepts


class AzureOpenAILLM:
    _instance = None

    def __new__(cls, config_file):
        if cls._instance is None:
            cls._instance = super(AzureOpenAILLM, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_file):
        if self._initialized:
            return

        self.config = toml.load(config_file)
        self.openai_api_type        = self.config['openai']['OPENAI_API_TYPE']
        self.openai_api_version     = self.config['openai']['OPENAI_API_VERSION']
        self.openai_api_base        = self.config['openai']['OPENAI_API_BASE'] 
        self.openai_chat_model      = self.config['openai']['OPENAI_CHAT_MODEL']
        self.openai_api_key         = self.config['openai']['OPENAI_API_KEY']
        self.openai_temp            = self.config['openai']['TEMP']
        self.openai_stream          = self.config['openai']['STREAM']
        self.openai_verbose         = self.config['openai']['VERBOSE']
        
        self.llm = self._create_llm(
            self.openai_api_type,
            self.openai_api_version,
            self.openai_api_base, 
            self.openai_chat_model, 
            self.openai_api_key,
            self.openai_temp,
            self.openai_stream,
            self.openai_verbose,
        )

        self._initialized = True

    def get_azure_openai_llm(self):
        return self.llm
    
    def _create_llm(
        self,
        openai_api_type,
        openai_api_version,
        openai_api_base, 
        openai_chat_model, 
        openai_api_key,
        openai_temp,
        openai_stream,
        openai_verbose,
    ):
        os.environ["OPENAI_API_TYPE"]               = openai_api_type
        os.environ["OPENAI_API_VERSION"]            = openai_api_version
        os.environ["AZURE_OPENAI_ENDPOINT"]         = openai_api_base
        os.environ["AZURE_OPENAI_API_KEY"]          = openai_api_key
        os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"]  = openai_chat_model
        
        return AzureChatOpenAI(
                    deployment_name     = openai_chat_model,
                    azure_endpoint      = openai_api_base,
                    temperature         = openai_temp,
                    streaming           = openai_stream,
                    verbose             = openai_verbose,
                )

class Azure_evaluate:
    def __init__(self):
        config_file = "./config.ini"
        os.environ["CONFIG_FILE"] = config_file
        self.llm_model = AzureOpenAILLM(os.environ["CONFIG_FILE"]).get_azure_openai_llm()
    def evaluate_answer(self, question, pred, answer):
        prompt="You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. " +\
        "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"+\
        "------"+\
        "##INSTRUCTIONS: "+\
        "- Focus on the meaningful match between the predicted answer and the correct answer.\n"+\
        "- Consider synonyms or paraphrases as valid matches.\n"+\
        "- Evaluate the correctness of the prediction compared to the answer."+\
        "Please evaluate the following question-answer pair:\n\n"+\
        f"Question: {question}\n"+\
        f"Correct Answer: {answer}\n"+\
        f"Predicted Answer: {pred}\n\n"+\
        "Provide your evaluation only as a Yes/No."+\
        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION."
        ans=self.llm_model.invoke([HumanMessage(content=prompt)])
        return ans.content


def build_transform(input_size):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size),
                 interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(
        image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
        for idx in range(num_segments)
    ])
    return frame_indices


def load_video(video_path, bound=None, input_size=448, max_num=1, nfps=1):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())
    pil_frames = []
    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    duration_sec = max_frame / fps
    num_frames_to_sample = max(1, int(round(duration_sec * nfps)))
    frame_indices = np.linspace(0, max_frame - 1, num_frames_to_sample, dtype=int)
    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
        pil_frames.append(img)
        img = dynamic_preprocess(
            img, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        pixel_values = copy.deepcopy(
            pixel_values[-1].unsqueeze(0)).to(torch.bfloat16)
        num_patches_list.append(pixel_values.shape[0])
        pixel_values_list.append(pixel_values)
    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list, pil_frames, len(frame_indices)


def get_extraction_question(human_prompt=True, category=False):
    if category:
        question = """<image>
Give me a list of important words to describe the **main** {} of the image (e.g. blue wheels, green eyes, zigzag pattern, tinted windows...).
Provide the list in this exact format: <characteristic 0>, <characteristic 1>, <characteristic 2>,...\n"""
    else:
        question = """<image>
Give me a list of important words to describe the **main** subject of the image (e.g. blue wheels, green eyes, zigzag pattern, tinted windows...).
Provide the list in this exact format: <characteristic 0>, <characteristic 1>, <characteristic 2>,...\n"""
    if human_prompt:
        question += "If the main subject is human, focus **only** on their face features (e.g. skin color, eyes, color, neck, hair,...), **not** their body features (e.g. clothes).\n"
    question += """Do no answer anything else than the list of important words.
Do not mention anything about the background or other objects in the image."""
    return question


def get_size_estimation_question(human_prompt=True, category=False):
    if category:
        question = "<image>\nPlease analyze the image and estimate the percentage of the total image area that the main {} occupies."
    else:
        question = "<image>\nPlease analyze the image and estimate the percentage of the total image area that the main subject occupies."
    if human_prompt:
        question += "If the main subject is a human, only estimate the image area that their **face** occupies, **not** their body."
    question += """ If you can not answer, say 0%.
Answer **only** the percentage.
Answer example:
50%"""
    return question


def get_reference_images_prefix_prompt(obj_list):
    """
    In this string, the images are represented by the placeholder <image>.
    The <image> have to be replaced afterward.
    """
    prompt = ""
    for i in range(len(obj_list)):
        prompt += f"Following image shows the entity '{obj_list[i].capitalize()}': Image: <image>.\n"
    return prompt


def get_video_suffix_prompt(nb_frames):
    """
    In this string, the images are represented by the placeholder <image>.
    The <image> have to be replaced afterward.
    """
    prompt = ("**new** video:\n"
              + ''.join([f'Frame{i+1}: <image>\n' for i in range(nb_frames)])
              )
    return prompt


def get_second_round_prefix_prompt(media="video"):
    prompt = (
        "Provide an answer to the following question based on the subjects that were present in the **video**.\n"
        + "Use subjects given names. Question:\n"
    )
    return prompt


def get_first_round_question(media="video"):
    question = (
        "Focusing on each subject's distinctive features:\n"
        + f"Check the presence of the subjects **one by one** in the **new** {media}.\n"
        + "Answer with the following template:\n"
        + "subject_name: yes/no.\n"
    )
    return question


def get_caption_question():
    question = "Caption the INFERENCE VIDEO.\n"
    return question

