"""Run the upstream REVIS hook and the VCD greedy rule on identical HF inputs."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256 as digest
import math
from pathlib import Path
import runpy
from time import perf_counter

import torch
from transformers import DynamicCache, LogitsProcessor, LogitsProcessorList

from check_stage0 import ROOT, sha256
from llava_runtime import continuation_ids, greedy_config
from run_revis_native import external_git, load_layer_symbols
from run_stage1 import parse_answer
from run_stage2 import execute_case, save_tensor
from stage1_data import atomic_write, jsonl, load_json, save_json
from stage5_data import read_case, retain
from stage5_engine import DevelopmentEngine, model_sample
from stage6_extensions import signature, verified_study
from stage6_score import PROTOCOL


class ContrastiveLogits(LogitsProcessor):
    def __init__(self, model, batch, distorted, alpha, beta):
        self.model, self.batch, self.distorted = model, batch, distorted
        self.alpha, self.beta = alpha, beta
        self.cache = DynamicCache()
        self.calls = 0

    def __call__(self, input_ids, scores):
        # A second independent cache follows the chosen clean-prefix tokens.
        expected = self.batch.input_ids.shape[1] + self.calls
        if input_ids.shape != (1, expected):
            raise RuntimeError("The contrastive stream did not receive the shared greedy prefix.")
        width = self.cache.get_seq_length()
        if width != (0 if self.calls == 0 else expected - 1):
            raise RuntimeError("Unexpected noisy cache length.")
        cache_position = torch.arange(width, expected, device=input_ids.device)
        noisy = self.model(input_ids=input_ids[:, width:],
                           attention_mask=torch.ones_like(input_ids),
                           cache_position=cache_position, past_key_values=self.cache,
                           pixel_values=self.distorted if self.calls == 0 else None,
                           use_cache=True, logits_to_keep=1, return_dict=True)
        self.cache = noisy.past_key_values
        self.calls += 1
        if self.alpha == 0:
            return scores
        cutoff = math.log(self.beta) + scores.max(dim=-1, keepdim=True).values
        return ((1 + self.alpha) * scores - self.alpha * noisy.logits[:, -1].float()).masked_fill(scores < cutoff, -torch.inf)


def repo_hook(engine, revis):
    config = load_json(ROOT / "configs/stage1.json")
    source = revis / "vector/llava15_none_image.pt"
    if sha256(source) != config["vector_sha256"]:
        raise ValueError("The pinned REVIS author vector changed.")
    symbols = load_layer_symbols(revis)
    vectors = torch.load(source, map_location="cpu", weights_only=True)
    index = config["layer"]
    layer = symbols["get_llm_layers_module"](engine.model)[index]
    hook = symbols["MADRSteeringHook_visual_only"](
        vectors[index + 1], index, config["alpha"], config["tau"], config["risk_gamma"],
    )
    hook.attach(layer)
    provenance = {"revis": external_git(revis, "rev-parse", "HEAD"), "hook_sha256": sha256(revis / "steering_utils/llm_layers.py"),
                  "vector_sha256": config["vector_sha256"], "layer": index, "vector_key": index + 1,
                  "alpha": config["alpha"], "tau": config["tau"], "risk_gamma": config["risk_gamma"],
                  "hook_scope": "all received positions, including full prefill"}
    return hook, provenance


@torch.inference_mode()
def vcd_case(engine, sample, image, noise, config, *, alpha):
    batch, _, metadata = engine.prepare(model_sample(sample), image)
    key = f"{engine.config['seed']}:{sample['image_sha256']}:{sample['text']}".encode()
    seed = int.from_bytes(digest(key).digest()[:8], "big") % (2**63)
    with torch.random.fork_rng(devices=[engine.model.device]):
        torch.manual_seed(seed)
        noisy = noise(batch.pixel_values, config["vcd_noise_step"])
    processor = ContrastiveLogits(engine.model, batch, noisy, alpha, config["vcd_beta"])
    start = perf_counter()
    settings = greedy_config(engine.model, engine.config[f"{sample['task']}_max_new_tokens"])
    out = engine.model.generate(**batch, generation_config=settings, logits_processor=LogitsProcessorList([processor]))
    generated = continuation_ids(out, batch.input_ids)
    if processor.calls != len(generated):
        raise RuntimeError("VCD did not execute its contrastive branch for every generated token.")
    return {**metadata, "answer": engine.processor.decode(generated, skip_special_tokens=True).strip(),
            "generated_token_ids": generated, "generation_seconds": perf_counter() - start,
            "contrastive_forwards": processor.calls, "noise_seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--upstream-dir", required=True, type=Path)
    parser.add_argument("--suite", required=True, choices=("random", "popular", "adversarial", "chair", "pairs"))
    parser.add_argument("--method", required=True, choices=("revis-repo", "vcd-greedy"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    study = verified_study(args.stage2_dir.resolve(), args.stage5_dir.resolve())
    inputs, thresholds, directions, config, frozen, data, _ = study
    root, manifest, inventory, rows = data[args.suite]
    external = load_json(PROTOCOL)["external"]
    config = {**config, "caption_max_new_tokens": frozen["formal_chair_max_new_tokens"]}
    repo = args.upstream_dir.resolve()
    expected = inputs["upstreams"]["REVIS"] if args.method == "revis-repo" else external["vcd_commit"]
    if external_git(repo, "rev-parse", "HEAD") != expected or external_git(repo, "status", "--porcelain"):
        raise ValueError("Use the clean pinned upstream checkout.")
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    suite_dir = args.run_dir.resolve() / args.suite
    output = suite_dir / args.method
    output.mkdir(parents=True, exist_ok=True)
    retain(suite_dir / "manifest.jsonl", jsonl(rows))
    if args.smoke:
        rows = rows[:8]
    engine = DevelopmentEngine(inputs, thresholds, directions, config, output, {})
    hook = None
    parameters = {"repo": expected}
    if args.method == "revis-repo":
        hook, provenance = repo_hook(engine, repo)
        parameters.update(provenance)
    else:
        noise_path = repo / "vcd_utils/vcd_add_noise.py"
        noise = runpy.run_path(str(noise_path))["add_diffusion_noise"]
        parameters.update(external, noise_sha256=sha256(noise_path),
                          combination_sha256=sha256(repo / "vcd_utils/vcd_sample.py"), decoding="greedy")

    def operation(sample, image):
        if hook is not None:
            result, _, _ = engine.generate(model_sample(sample), image, "baseline", bare=True)
        else:
            result = vcd_case(engine, sample, image, noise, external, alpha=external["vcd_alpha"])
            if args.smoke:
                clean, _, _ = engine.generate(model_sample(sample), image, "baseline", bare=True)
                zero = vcd_case(engine, sample, image, noise, external, alpha=0)
                if zero["generated_token_ids"] != clean["generated_token_ids"]:
                    raise RuntimeError("VCD alpha=0 differs from the one-stream greedy baseline.")
        if sample["task"] == "qa":
            result["prediction"] = parse_answer(result["answer"])
        return result

    try:
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            retain(output / "effective.json", jsonl([{
                **signature(inputs, config, frozen, manifest), **parameters, "smoke": args.smoke,
            }]))
            results = []
            for index, row in enumerate(rows, 1):
                path = output / "cases" / (row["id"].replace(":", "-") + ".pt")
                result = read_case(path, row)
                if result is None or args.retry_failures and result["status"] != "ok":
                    result = execute_case(root, inventory, row, operation)
                    save_tensor(path, result)
                results.append(result)
                if index % 50 == 0 or index == len(rows):
                    print(f"{args.method}: {index}/{len(rows)}", flush=True)
            atomic_write(output / ("smoke.jsonl" if args.smoke else "results.jsonl"), jsonl(results))
            counts = dict(Counter(row["status"] for row in results))
            save_json(output / "coverage.json", {"expected": len(rows), "counts": counts})
            if counts != {"ok": len(rows)}:
                raise RuntimeError(f"Incomplete external generation. Inspect {output}.")
    finally:
        if hook is not None:
            hook.detach()


if __name__ == "__main__":
    main()
