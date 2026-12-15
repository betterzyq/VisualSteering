"""Frozen LLaVA readouts on natural prefixes, neutral word probes and paired QA."""
import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageFilter
import torch
from transformers import __version__

from check_stage0 import git, sha256
from llava_runtime import greedy_config, continuation_ids, user_prompt
from run_stage1 import parse_answer
from run_stage2 import execute_case
from stage1_data import load_json, save_json, read_jsonl, atomic_write, jsonl
from stage5_data import CONFIG, retain, stage2_artifacts
from stage5_engine import DevelopmentEngine
from stage5_gate import fit_ridge, get_states
from stage10_pool import CFG, verify_pool

FEATURES = ["logp", "gap", "text_p", "text_gap", "affine", "ridge", "blur_delta",
            "layer_delta", "wrong_blur", "wrong_layer", "repeat_delta", "repeat_layer"]


def word_ends(pieces, position):
    if position + 1 == len(pieces):
        return True
    nxt = pieces[position + 1]
    return nxt.startswith("▁") or nxt == "</s>" or (nxt and nxt[0] in ".,:!?;()[]\"\n")


def blur(image, ratio):
    return image.filter(ImageFilter.GaussianBlur(radius=max(2, min(image.size) * ratio)))


def signals(logits, pos, tokens):
    vals = logits.float()
    top = vals.topk(2, dim=1)
    target = vals[pos, tokens]
    other = torch.where(tokens == top.indices[pos, 0], top.values[pos, 1], top.values[pos, 0])
    return target - torch.logsumexp(vals, dim=1)[pos], target - other


class Readout:
    def __init__(self, old, root, cfg):
        source = old / "stage2-coco-llava"
        inputs, _, threshold, directions = stage2_artifacts(source)
        self.cfg = cfg
        layer = cfg["feature_layer"]
        if layer != threshold["selected_layer"]:
            raise ValueError("Readout layer differs from v1 probe")
        diagnostics = load_json(old / "stage5-development/gate-diagnostics.json")
        cal = read_jsonl(source / "calibration-scores.jsonl")
        w, theta, _ = fit_ridge(get_states(cal, source / "cases/calibration", layer),
                                np.array([r["cohort"] for r in cal]), diagnostics["criteria"]["ridge_scale"])
        if abs(theta - diagnostics["ridge_theta"]) > 1e-8:
            raise ValueError("Original ridge not recovered")
        self.engine = DevelopmentEngine(inputs, threshold, directions, load_json(CONFIG), None, {})
        self.model, self.processor = self.engine.model, self.engine.processor
        self.tokenizer = self.processor.tokenizer
        self.ridge = torch.from_numpy(w).to(self.model.device)
        self.vocab = {int(k): v for k, v in load_json(root / "vocabulary.json").items()}
        self.probes = sorted(k for k, v in self.vocab.items() if v["probe"])
        self.eos = self.model.generation_config.eos_token_id
        self.meta = dict(model=inputs["model"], layer=layer, ridge_theta=theta, vocab=sha256(root/"vocabulary.json"),
                         direction=threshold["direction_sha256"], device=torch.cuda.get_device_name(),
                         transformers=__version__, torch=str(torch.__version__))

    def teacher(self, prefix, pixels, width, middle):
        hidden = []
        def capture(_module, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            hidden.append(h[0, -width:].clone())
        handle = self.engine.layer.register_forward_hook(capture) if middle else None
        try:
            z = self.model(input_ids=prefix, attention_mask=torch.ones_like(prefix), pixel_values=pixels,
                           use_cache=False, return_dict=True, logits_to_keep=width).logits[0].float()
        finally:
            if handle:
                handle.remove()
        z[:, self.eos] = -torch.inf
        if not middle:
            return z, None, None
        if len(hidden) != 1 or hidden[0].shape[0] != width:
            raise ValueError("Unexpected hidden readout")
        middle_logits = self.model.lm_head(self.model.model.language_model.norm(hidden[0])).float()
        middle_logits[:, self.eos] = -torch.inf
        return z, middle_logits, hidden[0]

    def extract(self, request, images, kind):
        prompt = user_prompt(self.processor, request, has_image=True)
        batch = self.processor(text=prompt, images=images[0], return_tensors="pt").to(self.model.device)
        text = self.tokenizer(user_prompt(self.processor, request, has_image=False),
                              return_tensors="pt").input_ids.to(self.model.device)
        tok, k = self.tokenizer, self.cfg["top_k"]
        choices, observations, extra = [], {}, []
        if kind == "word":
            extra = tok.encode(self.cfg["neutral_prefix"], add_special_tokens=False)
            if tok.decode(extra).strip() != self.cfg["neutral_prefix"]:
                raise ValueError("Neutral prefix encoding")
            width = 1
            choices = [(0, t) for t in self.probes]
        else:
            limit = self.cfg["caption_limit" if kind == "caption" else "qa_limit"]
            output = self.model.generate(**batch, generation_config=greedy_config(self.model, limit),
                                         return_dict_in_generate=True, output_logits=True)
            ids = continuation_ids(output.sequences, batch.input_ids)
            observations["ids"] = ids
            observations["answer"] = tok.decode(ids, skip_special_tokens=True).strip()
            width = len(ids) if kind == "caption" else 1
            if kind == "qa":
                decision = parse_answer(observations["answer"])
                observations["prediction"] = decision
                if self.engine.answer_ids.get(decision) == ids[0]:
                    choices = [(0, ids[0])]
            else:
                extra = ids[:-1]
                pieces = tok.convert_ids_to_tokens(ids)
                online = torch.cat(output.logits).float()
                if online.argmax(1).tolist() != ids:
                    raise ValueError("Processed greedy choices diverge from raw argmax")
                online[:, self.eos] = -torch.inf
                candidates = online.topk(k, dim=1).indices.tolist()
                observations["topk"] = candidates
                # Keep the whole eligible top-k for coverage. Only observed complete
                # emitted words enter the primary detector evaluation.
                for p, token in enumerate(ids):
                    if token == self.eos:
                        continue
                    for t in dict.fromkeys([token, *candidates[p]]):
                        if t in self.vocab and (t != token or word_ends(pieces, p)):
                            choices.append((p, t))
            del output
        if not choices:
            return {**observations, "events": []}
        pos, tokens = torch.tensor(choices, device=self.model.device).T
        tail = torch.tensor([extra], dtype=torch.long, device=self.model.device)
        prefix = torch.cat([batch.input_ids, tail], dim=1)
        text = torch.cat([text, tail], dim=1)
        z, mid, h = self.teacher(prefix, batch.pixel_values, width, True)
        p, gap = signals(z, pos, tokens)
        h = h.double()
        affine = -(h @ self.engine.w)[pos]
        ridge = -(h @ self.ridge)[pos]
        if kind == "caption":
            observations["replay_changes"] = sum(a != b for a, b in zip(z.argmax(1).tolist(), ids) if b != self.eos)
        delta = p - signals(mid, pos, tokens)[0]
        lp, lg = signals(self.teacher(text, None, width, False)[0], pos, tokens)
        def image_probs(image, with_mid):
            pixels = self.processor.image_processor(images=image, return_tensors="pt").pixel_values.to(self.model.device)
            values, internal, _ = self.teacher(prefix, pixels, width, with_mid)
            return signals(values, pos, tokens)[0], signals(internal, pos, tokens)[0] if with_mid else None

        weak, _ = image_probs(images[1], False)
        wrong, wrong_mid = image_probs(images[2], True)
        wrong_weak, _ = image_probs(images[3], False)
        repeated, repeated_mid = image_probs(images[0], True)
        if not torch.equal(p, repeated):
            raise RuntimeError("Unmodified image failed independent replay")
        matrix = torch.stack((p, gap, lp, lg, affine, ridge, p-weak, delta, wrong-wrong_weak, wrong-wrong_mid,
                              p-repeated, repeated-repeated_mid), dim=1)
        if not torch.isfinite(matrix).all():
            raise ValueError("Nonfinite signal")
        observations["events"] = [dict(position=a, token=b, x=x) for (a, b), x in zip(choices, matrix.tolist())]
        return observations

    @torch.inference_mode()
    def sample(self, image, partner, question):
        ratio = self.cfg["blur_ratio"]
        images = (image, blur(image, ratio), partner, blur(partner, ratio))
        return {kind: self.extract(request, images, kind) for kind, request in (
            ("caption", "Describe this image in detail."), ("word", "Describe this image in detail."),
            ("qa", question + self.engine.config["question_suffix"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_json(CFG)
    root = args.root.resolve()
    info = verify_pool(root)
    dirty = bool(git("status", "--porcelain"))
    if info["smoke"] != args.smoke or (not args.smoke and (dirty or info["dirty"])):
        raise ValueError("Require a clean checkout and correct pool")
    directory = root / str(args.block)
    meta = load_json(directory / "data.json")
    if (meta["pool_sha256"] != sha256(root / "pool.json")
            or meta["inventory_sha256"] != sha256(directory / "images.json")
            or meta["manifest_sha256"] != sha256(directory / "manifest.jsonl")):
        raise ValueError("Block inputs changed")
    rows = read_jsonl(directory / "manifest.jsonl")
    index = {r["image_id"]: r for r in rows}
    inventory = load_json(directory / "images.json")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Readout(args.old, root, cfg)
    signature = dict(commit=git("rev-parse", "HEAD"), dirty=dirty, features=FEATURES, model=engine.meta, data=meta)
    retain(directory / "run.json", json.dumps(signature, sort_keys=True, indent=2) + "\n")
    for j, row in enumerate(rows, 1):
        other = index[row["partner"]]
        if other["split"] != row["split"] or other["partner"] != row["image_id"]:
            raise ValueError("Pair isolation failure")
        path = directory / "cases" / f"{row['image_id']}.json"
        if not path.exists():
            def infer(sample, im):
                file = directory / "images" / other["image"]
                if sha256(file) != other["image_sha256"]:
                    raise ValueError(file)
                with Image.open(file) as img:
                    return engine.sample(im, img.convert("RGB"), sample["question"])
            result = execute_case(directory, inventory, row, infer)
            if result["status"] != "ok":
                save_json(directory / "failure.json", result)
                raise RuntimeError(result["error"])
            save_json(path, result)
        else:
            result = load_json(path)
            if result["status"] != "ok" or any(result[k] != v for k, v in row.items()):
                raise ValueError(path)
        if j % 10 == 0 or args.smoke:
            print("block", args.block, j, "/", len(rows), flush=True)
    atomic_write(directory / "results.jsonl", jsonl(load_json(directory/"cases"/f"{r['image_id']}.json") for r in rows))
    save_json(directory / "coverage.json", dict(rows=len(rows), sha256=sha256(directory/"results.jsonl")))


if __name__ == "__main__":
    main()
