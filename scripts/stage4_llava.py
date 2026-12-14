"""Image-basis cache and last-position LLaVA hook used by the Stage 4 protocol."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import torch

from llava_runtime import continuation_ids, greedy_config, load_llava, user_prompt
from run_stage2 import read_tensor, save_tensor
from stage4_control import intervene


def tensor_digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def mismatch_map(image_ids, seed):
    order = sorted(set(image_ids))
    if len(order) < 2:
        raise ValueError("A mismatch control requires at least two images.")
    random.Random(seed).shuffle(order)
    return dict(zip(order, order[1:] + order[:1]))


def orthogonality(basis):
    identity = torch.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    return (basis.mT @ basis - identity).abs().max().item()


class EvidenceExperiment:
    def __init__(self, inputs, boundary, directions, config, directory, mapping):
        self.model, self.processor = load_llava(Path(inputs["model_dir"]), inputs["llava_model_config"])
        self.config = config
        self.boundary = boundary
        index = boundary["selected_layer"]
        self.layer = self.model.model.language_model.layers[index]
        self.width = self.model.config.text_config.hidden_size
        self.w = directions["unit_visual"][index].to(self.model.device, dtype=torch.float64)
        self.v = directions["visual"][index].to(self.model.device, dtype=torch.float32)
        if self.w.shape != (self.width,) or self.v.shape != self.w.shape:
            raise ValueError("Calibrated directions do not match the decoder width.")
        if not torch.isfinite(self.w).all().item() or abs(self.w.norm().item() - 1.0) > 1e-6:
            raise ValueError("Calibrated direction units are invalid.")
        if not torch.isfinite(self.v).all().item() or self.v.norm().item() == 0:
            raise ValueError("The calibrated REVIS vector is invalid.")
        self.theta = boundary["affine"]["theta"]
        self.tau = boundary["revis"]["tau"]
        self.directory = directory
        self.mapping = mapping
        self.bases = {}
        self.random_bases = {}
        self.builds = 0
        self.online_forwards = 0

    def prepare(self, sample, image):
        text = sample["text"]
        if sample["task"] == "qa":
            text += self.config["question_suffix"]
        prompt = user_prompt(self.processor, text, has_image=True)
        batch = self.processor(text=prompt, images=image, padding=True, return_tensors="pt")
        mask = batch.input_ids[0] == self.model.config.image_token_index
        indices = mask.nonzero().flatten()
        if batch.input_ids.shape[0] != 1 or indices.numel() == 0 or mask[-1].item():
            raise RuntimeError("Expected an image-bearing single prompt with a text-only last state.")
        if indices.numel() != indices[-1].item() - indices[0].item() + 1:
            raise RuntimeError("The single-image placeholder was not expanded contiguously.")
        vision = self.model.config.vision_config
        count = (vision.image_size // vision.patch_size) ** 2
        if indices.numel() != count or list(batch.pixel_values.shape[-2:]) != [vision.image_size] * 2:
            raise RuntimeError("The processor's image positions or pixel shape differ from the vision config.")
        prefix_hash = tensor_digest(batch.input_ids[0, :indices[-1].item() + 1])
        meta = {
            "prompt": prompt,
            "input_tokens": mask.numel(),
            "prompt_ids_sha256": tensor_digest(batch.input_ids),
            "pixel_tensor_sha256": tensor_digest(batch.pixel_values),
            "visual_prefix_sha256": prefix_hash,
            "image_token_count": indices.numel(),
            "image_positions": [indices[0].item(), indices[-1].item()],
            "pixel_values_shape": list(batch.pixel_values.shape),
        }
        return batch.to(self.model.device), mask.to(self.model.device), meta

    def current_basis(self, sample, metadata, visual_states=None):
        image = sample["image"]
        expected = {
            "image": image,
            "image_sha256": sample["image_sha256"],
            "pixel_tensor_sha256": metadata["pixel_tensor_sha256"],
            "visual_prefix_sha256": metadata["visual_prefix_sha256"],
            "layer": self.boundary["selected_layer"],
            "centered": self.config["center"],
            "rank": self.config["rank"],
        }
        if image not in self.bases:
            path = self.directory / "basis-cache" / f"{sample['image_id']}.pt"
            if path.is_file():
                entry = read_tensor(path)
            else:
                if visual_states is None:
                    raise RuntimeError(f"No offline basis available for {image}.")
                torch.cuda.synchronize()
                start = perf_counter()
                x = visual_states.float()
                if self.config["center"]:
                    x = x - x.mean(dim=0, keepdim=True)
                _, singular, vh = torch.linalg.svd(x, full_matrices=False, driver="gesvd")
                cutoff = torch.finfo(x.dtype).eps * max(x.shape) * singular[0]
                effective = int((singular > cutoff).sum().item())
                r = self.config["rank"]
                if effective < r:
                    raise RuntimeError(f"Visual effective rank {effective} is less than requested rank {r}.")
                raw_basis = vh[:r].mT.contiguous()
                error = orthogonality(raw_basis)
                svd_seconds = perf_counter() - start
                entry = {
                    "source": expected,
                    "basis": raw_basis.cpu(),
                    "metadata": {
                        "id": f"image:{image}",
                        "effective_rank": r,
                        "numerical_rank": effective,
                        "visual_state_shape": list(x.shape),
                        "svd_dtype": "torch.float32",
                        "svd_seconds": svd_seconds,
                        "raw_orthogonality_error": error,
                        "leading_singular_values": singular[:r].tolist(),
                        "raw_basis_sha256": tensor_digest(raw_basis),
                        "source_sample": sample["id"],
                    },
                }
                save_tensor(path, entry)
                self.builds += 1
            if entry["metadata"]["raw_basis_sha256"] != tensor_digest(entry["basis"]):
                raise ValueError(f"The cached visual basis changed for {image}.")
            # One canonicalization per cached basis keeps strict projection arithmetic stable.
            q = torch.linalg.qr(entry["basis"].double(), mode="reduced").Q.to(self.model.device)
            entry["metadata"]["solver_orthogonality_error"] = orthogonality(q)
            self.bases[image] = (q, entry["source"], entry["metadata"])
        q, signature, info = self.bases[image]
        if signature != expected:
            raise ValueError(f"Image, processor pixels or visual prefix differ for {image}.")
        return q, info

    def selected_basis(self, method, image, current):
        q, info = current
        if method == "mismatch-strict":
            q, _, info = self.bases[self.mapping[image]]
        elif method == "random-strict":
            if image not in self.random_bases:
                key = f"{self.config['seed']}:{image}".encode()
                seed = int.from_bytes(sha256(key).digest()[:8], "big") % (2**63)
                random = torch.randn(
                    (self.width, q.shape[1]), dtype=torch.float64,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                )
                basis = torch.linalg.qr(random, mode="reduced").Q
                self.random_bases[image] = (basis.to(self.model.device), {
                    "id": f"random:{image}", "seed": seed,
                    "effective_rank": q.shape[1], "orthogonality_error": orthogonality(basis),
                    "basis_sha256": tensor_digest(basis),
                })
            q, info = self.random_bases[image]
        if q.shape != current[0].shape:
            raise RuntimeError("Image and control bases have different ranks.")
        return q, info

    def evaluate_state(self, h, sample, current, method, *, theta=None, rho=None, enabled=True):
        basis, info = self.selected_basis(method, sample["image"], current)
        if rho is None:
            rho = self.config["total_budget"]
        written, trace = intervene(
            h, self.w, self.v, self.theta if theta is None else theta,
            self.tau, rho, current[0], basis, method, self.config, enabled=enabled,
        )
        trace.update(
            image_basis_id=current[1]["id"], constraint_basis_id=info["id"],
            basis_rank=basis.shape[1],
        )
        if method == "random-strict":
            trace.update(
                random_basis_seed=info["seed"], random_basis_sha256=info["basis_sha256"],
                random_basis_orthogonality_error=info["orthogonality_error"],
            )
        return written, trace

    @torch.inference_mode()
    def generate(self, sample, image, method, *, bare=False, capture=False, audit=False,
                 max_tokens=None, theta=None, rho=None, enabled=True, interrupt=False):
        batch, mask, meta = self.prepare(sample, image)
        trace, visual_calls = [], []
        current = None
        captured = None

        def observe_vision(_module, _args, output):
            visual_calls.append(list(output.last_hidden_state.shape))

        def hook(_module, _args, kw, output):
            nonlocal current, captured
            hidden = output[0] if isinstance(output, tuple) else output
            positions = kw["cache_position"]
            first, last = positions[0].item(), positions[-1].item()
            prefill = first == 0
            if hidden.shape != (1, positions.numel(), self.width):
                raise RuntimeError(f"Decoder-state shape {tuple(hidden.shape)} differs from cache positions.")
            if prefill:
                if current is not None or last != mask.numel() - 1 or hidden.shape[1] != mask.numel():
                    raise RuntimeError("Decoder prefill does not align with the processor image mask.")
                visual = hidden[0, mask] if sample["image"] not in self.bases else None
                current = self.current_basis(sample, meta, visual)
                if capture:
                    captured = hidden[0, -1].detach().cpu().clone()
            elif current is None or hidden.shape[1] != 1 or first != mask.numel() + len(trace) - 1:
                raise RuntimeError("Unexpected timing or position during KV-cache decoding.")
            if interrupt and not prefill:
                raise RuntimeError("Stage 4 controlled interruption")
            last_state = hidden[0, -1]
            written, step = self.evaluate_state(
                last_state, sample, current, method, theta=theta, rho=rho, enabled=enabled
            )
            trace.append({
                "call": len(trace), "phase": "prefill" if prefill else "decode",
                "cache_class": type(kw.get("past_key_value")).__name__,
                "cache_positions": [first, last], "hidden_shape": list(hidden.shape),
                "dtype": str(hidden.dtype), "image_positions_changed": 0, **step,
            })
            if step["actual_trigger"]:
                updated = hidden.clone()
                updated[0, -1] = written
                if prefill and not torch.equal(updated[0, mask], hidden[0, mask]):
                    raise RuntimeError("An intervention modified an image token.")
                return (updated, *output[1:]) if isinstance(output, tuple) else updated
            return None

        if max_tokens is None:
            max_tokens = self.config[f"{sample['task']}_max_new_tokens"]
        decoding = greedy_config(self.model, max_tokens)
        if interrupt:
            decoding.min_new_tokens = max_tokens
        start = perf_counter()
        with ExitStack() as handles:
            if not bare:
                handles.callback(self.layer.register_forward_hook(hook, with_kwargs=True).remove)
            if audit or capture:
                handles.callback(self.model.model.vision_tower.register_forward_hook(observe_vision).remove)
            self.online_forwards += 1
            output = self.model.generate(
                **batch, generation_config=decoding, return_dict_in_generate=True, output_logits=audit,
            )
            ids = continuation_ids(output.sequences, batch.input_ids)
        if (audit or capture) and len(visual_calls) != 1:
            raise RuntimeError("Expected exactly one vision encoder call.")
        if not bare and (len(trace) != len(ids) or trace[0]["cache_class"] != "DynamicCache"):
            raise RuntimeError("Hook call count or cache implementation differs from the generation protocol.")
        return {
            **meta,
            "answer": self.processor.decode(ids, skip_special_tokens=True).strip(),
            "generated_token_ids": ids,
            "trace": trace,
            "vision_output_shapes": visual_calls,
            "generation_seconds": perf_counter() - start,
        }, captured, output.logits[0][0].float().cpu() if audit else None
