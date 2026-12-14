"""Capture unedited decoder-block outputs for Stage 2 contrasts and calibration."""

from contextlib import ExitStack
from pathlib import Path

import torch

from llava_runtime import continuation_ids, greedy_config, load_llava, user_prompt
from run_stage1 import parse_answer


class ActivationReader:
    def __init__(self, inputs):
        self.model, self.processor = load_llava(
            Path(inputs["model_dir"]), inputs["llava_model_config"]
        )
        self.layers = self.model.model.language_model.layers
        self.width = self.model.config.text_config.hidden_size
        self.eos = self.processor.tokenizer.eos_token_id
        if self.eos != self.model.generation_config.eos_token_id:
            raise ValueError("The model and tokenizer disagree about EOS.")
        self.config = inputs["config"]
        self.decoding = greedy_config(self.model, self.config["inference"]["max_new_tokens"])

    def encode(self, prompt, image):
        batch = self.processor(
            text=prompt, images=image, padding=True, return_tensors="pt",
        ).to(self.model.device)
        ids = batch.input_ids
        image_count = int((ids == self.model.config.image_token_index).sum().item())
        if ids.shape[0] != 1 or (image_count > 0) != (image is not None):
            raise RuntimeError("Unexpected image tokens or batch size for the requested condition.")
        return batch, {
            "input_tokens": ids.shape[-1],
            "read_position": ids.shape[-1] - 1,
            "read_token_id": int(ids[0, -1].item()),
            "image_tokens": image_count,
        }

    def capture(self, batch, generate):
        states = [None] * len(self.layers)
        seq = batch.input_ids.shape[-1]

        def hook_for(index):
            def collect(_module, _args, kwargs, output):
                if states[index] is None:
                    hidden = output[0] if isinstance(output, tuple) else output
                    positions = kwargs["cache_position"]
                    if hidden.shape != (1, seq, self.width) or positions.numel() != seq:
                        raise RuntimeError(f"Layer {index} did not receive the complete prefill.")
                    if index == 0 and (int(positions[0].item()) != 0 or int(positions[-1].item()) != seq - 1):
                        raise RuntimeError(f"Unexpected cache positions during layer {index} capture.")
                    states[index] = hidden[0, -1].detach().clone()
            return collect

        with ExitStack() as handles:
            for index, layer in enumerate(self.layers):
                hook = layer.register_forward_hook(hook_for(index), with_kwargs=True)
                handles.callback(hook.remove)
            with torch.inference_mode():
                sequences = (
                    self.model.generate(**batch, generation_config=self.decoding)
                    if generate
                    else None
                )
                if not generate:
                    self.model(**batch, use_cache=False, logits_to_keep=1)
        if any(item is None for item in states):
            raise RuntimeError("Missing first-call decoder outputs.")
        return torch.stack(states).cpu(), sequences

    def completion(self, question, answer, image):
        prefix = user_prompt(self.processor, question, has_image=image is not None)
        prompt = prefix + " " + answer + self.processor.tokenizer.eos_token
        batch, info = self.encode(prompt, image)
        if info["read_token_id"] != self.eos:
            raise RuntimeError("The supplied assistant completion does not end at a real EOS token.")
        state, _ = self.capture(batch, generate=False)
        return state, {
            **info,
            "template": prefix + " {assistant_text}" + self.processor.tokenizer.eos_token,
        }

    def extract(self, row, image):
        conf = self.config["extraction"]
        variants = {
            "image_correct": (row["correct"], image),
            "no_image_correct": (row["correct"], None),
            "no_image_hallucinated": (row["hallucinated"], None),
            "no_image_refusal": (conf["refusal"], None),
        }
        states, info = {}, {}
        for key, (answer, current_image) in variants.items():
            states[key], info[key] = self.completion(conf["prompt"], answer, current_image)
        return {
            "raw": states["image_correct"].float() - states["no_image_correct"].float(),
            "prior": states["no_image_hallucinated"].float() - states["no_image_refusal"].float(),
            "conditions": info,
        }

    def answer(self, row, image):
        prompt = user_prompt(
            self.processor, row["text"] + self.config["inference"]["question_suffix"], has_image=True
        )
        batch, info = self.encode(prompt, image)
        state, sequences = self.capture(batch, generate=True)
        ids = continuation_ids(sequences, batch.input_ids)
        text = self.processor.decode(ids, skip_special_tokens=True).strip()
        return {
            "state": state, "prompt": prompt, **info,
            "generated_token_ids": ids, "answer": text, "prediction": parse_answer(text),
        }

    def metadata(self):
        return {
            "device": torch.cuda.get_device_name(),
            "torch_cuda": torch.version.cuda,
            "dtype": str(self.model.dtype),
            "attention": self.model.config.text_config._attn_implementation,
            "processor": type(self.processor).__name__,
            "image_processor": type(self.processor.image_processor).__name__,
            "tokenizer": type(self.processor.tokenizer).__name__,
            "image_crop_size": self.processor.image_processor.crop_size,
            "image_token_id": self.model.config.image_token_index,
            "eos_token_id": self.eos,
            "layers": len(self.layers),
            "hidden_size": self.width,
            "layer_numbering": "zero-based raw decoder block outputs before model final norm",
            "batch_size": 1,
            "generation": {
                key: getattr(self.decoding, key)
                for key in ("max_new_tokens", "do_sample", "num_beams", "use_cache", "eos_token_id")
            },
        }
