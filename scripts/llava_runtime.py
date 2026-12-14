"""Shared offline LLaVA loading, prompt preparation, and greedy readout."""

from copy import deepcopy

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration


def load_llava(model_dir, config):
    processor = AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
    )
    classes = {
        "processor": type(processor).__name__,
        "image_processor": type(processor.image_processor).__name__,
        "tokenizer": type(processor.tokenizer).__name__,
    }
    for component, actual in classes.items():
        if actual != config[component]:
            raise ValueError(f"Expected {config[component]} for {component}, got {actual}.")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=getattr(torch, config["dtype"]),
        local_files_only=True,
        use_safetensors=True,
        device_map={"": "cuda:0"},
        attn_implementation=config["attention"],
    ).eval()
    return model, processor


def user_prompt(processor, question, has_image):
    content = [{"type": "image"}] if has_image else []
    content.append({"type": "text", "text": question})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


def greedy_config(model, max_new_tokens):
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.num_beams = 1
    config.use_cache = True
    config.max_new_tokens = max_new_tokens
    return config


def continuation_ids(sequences, input_ids):
    width = input_ids.shape[-1]
    if not torch.equal(sequences[0, :width], input_ids[0]):
        raise RuntimeError("Generated sequences did not preserve the input IDs.")
    ids = sequences[0, width:].tolist()
    if not ids:
        raise RuntimeError("The model returned zero generated tokens.")
    return ids
