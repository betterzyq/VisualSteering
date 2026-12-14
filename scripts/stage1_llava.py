"""Shared LLaVA generation and decoder interventions for the Stage 1 smoke runs."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, LlavaForConditionalGeneration

from run_revis_native import load_layer_symbols, verify_upstream


class LlavaSmoke:
    def __init__(self, inputs, revis_dir):
        self.config = inputs["config"]
        self.model_dir = Path(inputs["model_dir"])
        model_config = self.config["model"]
        self.vector_path = verify_upstream(revis_dir, inputs)
        self.processor = AutoProcessor.from_pretrained(
            self.model_dir, local_files_only=True, trust_remote_code=False,
        )
        processor_classes = {
            "processor": type(self.processor).__name__,
            "image_processor": type(self.processor.image_processor).__name__,
            "tokenizer": type(self.processor.tokenizer).__name__,
        }
        for component, actual in processor_classes.items():
            if actual != model_config[component]:
                raise ValueError(f"Expected {model_config[component]} for {component}, got {actual}.")
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_dir,
            torch_dtype=getattr(torch, model_config["dtype"]),
            local_files_only=True,
            use_safetensors=True,
            device_map={"": "cuda:0"},
            attn_implementation=model_config["attention"],
        ).eval()
        symbols = load_layer_symbols(revis_dir)
        layers = symbols["get_llm_layers_module"](self.model)
        index = self.config["layer"]
        if index < 0 or index >= len(layers):
            raise ValueError(f"Decoder block {index} outside the model's {len(layers)} blocks.")
        self.layer = layers[index]
        self.repo_hook = symbols["MADRSteeringHook_visual_only"]
        key = index + 1
        vectors = torch.load(str(self.vector_path), map_location="cpu", weights_only=True)
        self.direction = vectors[key]["visual"].to(self.model.device, dtype=torch.float32)
        width = self.model.config.text_config.hidden_size
        if self.direction.shape != (width,) or not torch.isfinite(self.direction).all().item():
            raise ValueError(f"Vector key {key} must contain a finite ({width},) direction.")
        norm = self.direction.norm().item()
        if norm == 0:
            raise ValueError(f"Vector key {key} has a zero direction.")
        self.layer_info = {
            "decoder_path": f"model.language_model.layers.{index}",
            "decoder_index_zero_based": index,
            "decoder_blocks": len(layers),
            "decoder_class": type(self.layer).__name__,
            "vector_file": str(self.vector_path),
            "vector_sha256": self.config["vector_sha256"],
            "vector_key": key,
            "vector_checkpoint_family": "LLaVA-1.5",
            "vector_source_model_revision": None,
            "vector_shape": list(vectors[key]["visual"].shape),
            "vector_dtype": str(vectors[key]["visual"].dtype),
            "vector_norm": norm,
        }
        self.decoding = deepcopy(self.model.generation_config)
        self.decoding.do_sample = False
        self.decoding.num_beams = 1
        self.decoding.use_cache = True
        self.decoding.max_new_tokens = self.config["max_new_tokens"]

    def prepare(self, image, question):
        conversation = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question + self.config["prompt_suffix"]},
            ],
        }]
        prompt = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        batch = self.processor(
            text=prompt, images=image, padding=True, return_tensors="pt"
        ).to(self.model.device)
        if batch.input_ids.shape[0] != 1:
            raise ValueError("This smoke protocol requires batch size 1.")
        image_mask = batch.input_ids[0] == self.model.config.image_token_index
        if not image_mask.any().item():
            raise ValueError("The processor returned zero image positions.")
        return prompt, batch, image_mask

    def decoder_hook(self, method, alpha, tau, image_mask, trace, skip_prefill):
        if method == "empty":
            return lambda _layer, _args, _kwargs, _output: None

        original = self.repo_hook(
            vectors={"visual": self.direction}, layer_idx=self.config["layer"],
            alpha_vis=alpha, tau_low=tau, risk_gamma=self.config["risk_gamma"],
        )
        image_count = image_mask.numel()

        def steer(layer, args, kwargs, output):
            h = output[0] if isinstance(output, tuple) else output
            positions = kwargs["cache_position"]
            start, end = positions[0].item(), positions[-1].item()
            prefill = start == 0
            if h.ndim != 3 or h.shape[0] != 1 or h.shape[1] != positions.numel():
                raise RuntimeError(f"Unexpected LLaVA decoder shape {tuple(h.shape)}.")
            if prefill and h.shape[1] != image_count:
                raise RuntimeError("Decoder prefill and processor positions have different lengths.")

            active = not (prefill and skip_prefill)
            if method == "revis-repo":
                risk = original._compute_risk(h)[0]
                output = original.hook_fn(layer, args, output) if active else output
                written = output[0] if isinstance(output, tuple) else output
                after = original._compute_risk(written[:, -1:, :]).item()
            else:
                last = h[0, -1]
                risk = -F.cosine_similarity(last.float(), self.direction, dim=0).reshape(1)
                written = h
                if active and (risk > tau).item():
                    written = h.clone()
                    written[0, -1] = (last.float() + alpha * self.direction).to(h.dtype)
                    output = (written, *output[1:]) if isinstance(output, tuple) else written
                after = (-F.cosine_similarity(written[0, -1].float(), self.direction, dim=0)).item()

            changed = (written[0] != h[0]).any(dim=-1)
            trace.append({
                "call": len(trace),
                "phase": "prefill" if prefill else "decode",
                "hidden_shape": list(h.shape),
                "hidden_dtype": str(h.dtype),
                "cache_class": type(kwargs.get("past_key_value")).__name__,
                "cache_position_first": start,
                "cache_position_last": end,
                "scored_positions": risk.numel(),
                "gated_positions": int((risk > tau).sum().item()) if active else 0,
                "changed_positions": int(changed.sum().item()),
                "changed_image_positions": int((changed & image_mask).sum().item()) if prefill else 0,
                "last_position_changed": bool(changed[-1].item()),
                "risk_last_before": risk[-1].item(),
                "risk_last_after": after,
                "risk_max_before": risk.max().item(),
                "last_delta_norm": (written[0, -1].float() - h[0, -1].float()).norm().item(),
            })
            return output

        return steer

    @torch.inference_mode()
    def generate(self, prepared, method, *, alpha=None, tau=None, audit=False, skip_prefill=False):
        prompt, batch, image_mask = prepared
        trace = []
        vision_calls = []
        generation = self.decoding
        start = perf_counter()
        with ExitStack() as hooks:
            if method != "baseline":
                hook = self.layer.register_forward_hook(
                    self.decoder_hook(
                        method, self.config["alpha"] if alpha is None else alpha,
                        self.config["tau"] if tau is None else tau, image_mask, trace, skip_prefill,
                    ),
                    with_kwargs=True,
                )
                hooks.callback(hook.remove)
            if audit:
                generation = deepcopy(generation)
                generation.max_new_tokens = self.config["audit"]["max_new_tokens"]
                generation.min_new_tokens = generation.max_new_tokens

                def observe_vision(_layer, _args, output):
                    vision_calls.append(list(output.last_hidden_state.shape))

                hook = self.model.model.vision_tower.register_forward_hook(observe_vision)
                hooks.callback(hook.remove)
            out = self.model.generate(
                **batch, generation_config=generation,
                return_dict_in_generate=True, output_logits=audit,
            )
            width = batch.input_ids.shape[-1]
            if not torch.equal(out.sequences[0, :width], batch.input_ids[0]):
                raise RuntimeError("Generated sequences did not preserve the input IDs.")
            ids = out.sequences[0, width:].tolist()
        if not ids:
            raise RuntimeError("The model returned zero generated tokens.")
        if audit and len(vision_calls) != 1:
            raise RuntimeError("Expected one vision tower call for each image prompt.")
        return {
            "prompt": prompt,
            "input_token_count": width,
            "image_token_count": int(image_mask.sum().item()),
            "pixel_values_shape": list(batch.pixel_values.shape),
            "generated_token_ids": ids,
            "answer": self.processor.decode(ids, skip_special_tokens=True).strip(),
            "trace": trace,
            "vision_output_shapes": vision_calls if audit else None,
            "generation_seconds": perf_counter() - start,
        }, out.logits[0][0].float().cpu() if audit else None

    def runtime_info(self):
        properties = torch.cuda.get_device_properties(0)
        return {
            "device": properties.name,
            "total_memory_bytes": properties.total_memory,
            "torch_cuda": torch.version.cuda,
            "dtype": str(self.model.dtype),
            "attention": self.model.config.text_config._attn_implementation,
            "processor": type(self.processor).__name__,
            "image_processor": type(self.processor.image_processor).__name__,
            "tokenizer": type(self.processor.tokenizer).__name__,
            "image_crop_size": self.processor.image_processor.crop_size,
            "image_token_id": self.model.config.image_token_index,
            "batch_size": 1,
            "generation": {
                key: getattr(self.decoding, key)
                for key in (
                    "max_new_tokens", "do_sample", "num_beams", "use_cache",
                    "eos_token_id", "pad_token_id", "bos_token_id",
                )
            },
            "layer": self.layer_info,
        }
