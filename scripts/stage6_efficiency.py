"""Measure first-token latency and steady decoding after the image basis is cached."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from check_stage0 import git, sha256
from run_stage2 import execute_case
from stage1_data import atomic_write, jsonl, load_json, save_json
from stage4_llava import mismatch_map
from stage5_engine import DevelopmentEngine, model_sample
from stage5_formal import FORMAL_METHODS
from stage6_extensions import cache_original_bases, signature, verified_study
from stage6_metrics import trigger_result
from stage6_score import PROTOCOL


class FirstToken(StoppingCriteria):
    def __init__(self):
        self.elapsed = None
        self.start = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.elapsed is None:
            torch.cuda.synchronize()
            self.elapsed = perf_counter() - self.start
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def measured_decode(engine, sample, image, method, tokens):
    observer = FirstToken()
    original = engine.model.generate

    def call(*pos, **kwargs):
        kwargs["generation_config"].min_new_tokens = tokens
        kwargs["stopping_criteria"] = StoppingCriteriaList([observer])
        torch.cuda.synchronize()
        observer.start = perf_counter()
        result = original(*pos, **kwargs)
        torch.cuda.synchronize()
        observer.total = perf_counter() - observer.start
        return result

    with patch.object(engine.model, "generate", call):
        out, _, _ = engine.generate(model_sample(sample), image, method, max_tokens=tokens)
    if len(out["generated_token_ids"]) != tokens or not 0 < observer.elapsed < observer.total:
        raise RuntimeError("Efficiency budget or first-token observer failed.")
    return {**out, "ttft_seconds": observer.elapsed, "model_generation_seconds": observer.total,
            "decode_tokens_per_second": (tokens - 1) / (observer.total - observer.elapsed)}


def write_efficiency_table(path, output):
    fields = ("method", "timed_rows", "failed_rows", "svd_ms_median", "ttft_ms_p50", "ttft_ms_p90", "decode_tok_s_p50",
              "decode_tok_s_p90", "peak_allocated_gib", "prefill_triggers", "prefill_writebacks", "decode_triggers",
              "decode_writebacks", "prefill_unreachable_rate", "decode_unreachable_rate")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for method, row in output["methods"].items():
            prefill, decode = (row["trace"][phase] for phase in ("prefill", "decode"))
            success = row["statuses"].get("ok", 0)
            writer.writerow({
                "method": method, "timed_rows": success, "failed_rows": sum(row["statuses"].values()) - success,
                "svd_ms_median": 1000 * float(np.median(output["basis_svd_seconds"])),
                "ttft_ms_p50": 1000 * row["ttft_seconds"][0] if success else None,
                "ttft_ms_p90": 1000 * row["ttft_seconds"][1] if success else None,
                "decode_tok_s_p50": row["decode_tokens_per_second"][0] if success else None,
                "decode_tok_s_p90": row["decode_tokens_per_second"][1] if success else None,
                "peak_allocated_gib": row["peak_bytes"] / (2**30),
                "prefill_triggers": prefill["candidate_positions"], "prefill_writebacks": prefill["applied_positions"],
                "decode_triggers": decode["candidate_positions"], "decode_writebacks": decode["applied_positions"],
                "prefill_unreachable_rate": prefill["total_unreachable_rate_given_candidate"],
                "decode_unreachable_rate": decode["total_unreachable_rate_given_candidate"],
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage5-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    settings = load_json(PROTOCOL)["efficiency"]
    inputs, thresholds, directions, config, frozen, data, gate = verified_study(
        args.stage2_dir.resolve(), args.stage5_dir.resolve(),
    )
    root, needle, inventory, rows = data[settings["suite"]]
    unique = {}
    for row in rows:
        unique.setdefault(row["image_id"], row)
    rng = random.Random(settings["seed"])
    samples = rng.sample(list(unique.values()), settings["images"] + settings["warmup"])
    warmup, benchmark = samples[:settings["warmup"]], samples[settings["warmup"]:]
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    atomic_write(manifest, jsonl(benchmark))
    config = {**config, "caption_max_new_tokens": frozen["formal_chair_max_new_tokens"]}
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = DevelopmentEngine(inputs, thresholds, directions, config, out,
                               mismatch_map((row["image"] for row in samples), config["seed"]))
    engine.set_gate(gate)
    engine.profile = frozen["profile"]
    cache_original_bases(engine, root, inventory, samples)
    names = ("baseline", "revis-formula", "unprotected-min", "image-protected", "mismatch-protected", "random-protected",
             "image-strict", "affine-fixed")
    output = {"git_sha": git("rev-parse", "HEAD"), "settings": settings,
              "source_manifest_sha256": sha256(needle), "signature": signature(inputs, config, frozen, manifest),
              "basis_svd_seconds": [engine.bases[row["image"]][2]["svd_seconds"] for row in benchmark], "methods": {}}
    for name in names:
        engine.profile = {**frozen["profile"], "epsilon_ratio": 0.0} if name == "image-strict" else frozen["profile"]

        def run(sample, image):
            return measured_decode(engine, sample, image, FORMAL_METHODS[name], settings["new_tokens"])

        warm = [execute_case(root, inventory, row, run) for row in warmup]
        if any(row["status"] != "ok" for row in warm):
            atomic_write(out / f"{name}-warmup-errors.jsonl", jsonl(row for row in warm if row["status"] != "ok"))
            raise RuntimeError(f"Efficiency warm-up failed for {name}.")
        torch.cuda.reset_peak_memory_stats()
        measured = [execute_case(root, inventory, row, run) for row in benchmark]
        statuses = dict(Counter(row["status"] for row in measured))
        atomic_write(out / f"{name}.jsonl", jsonl(measured))
        ok = [row for row in measured if row["status"] == "ok"]
        output["methods"][name] = {"statuses": statuses, "peak_bytes": torch.cuda.max_memory_allocated(),
                                    "trace": trigger_result(measured)}
        for field in ("ttft_seconds", "decode_tokens_per_second", "model_generation_seconds"):
            values = [row[field] for row in ok]
            output["methods"][name][field] = np.quantile(values, [0.5, 0.9]).tolist() if values else None
        save_json(out / "efficiency.json", output)
        write_efficiency_table(out / "efficiency-table.csv", output)
        if statuses != {"ok": len(benchmark)}:
            raise RuntimeError(f"Incomplete efficiency sample coverage: {name}.")
        print(name, output["methods"][name]["ttft_seconds"], output["methods"][name]["decode_tokens_per_second"], flush=True)


if __name__ == "__main__":
    main()
