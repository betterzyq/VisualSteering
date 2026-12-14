"""Profile nested online steering costs by replaying the frozen efficiency sample."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

import stage4_control
from check_stage0 import sha256
from run_stage2 import execute_case
from stage1_data import load_json, read_jsonl, save_json
from stage4_llava import mismatch_map
from stage5_engine import DevelopmentEngine
from stage5_formal import FORMAL_METHODS
from stage6_efficiency import measured_decode
from stage6_extensions import cache_original_bases, signature, verified_study
from stage6_score import PROTOCOL, verified_rows


def now():
    torch.cuda.synchronize()
    return perf_counter()


def timed_decode(engine, sample, image, method, tokens):
    steps = []

    def start(_module, _args):
        steps.append({"solver": 0.0, "audit": 0.0, "projection_checks": 0.0, "start": now()})

    def end(_module, _args, _output):
        step = steps[-1]
        step["forward"] = now() - step.pop("start")
        step["other_forward"] = step["forward"] - step["controller"]
        if step["other_forward"] <= 0:
            raise RuntimeError("Controller timing is not nested in a model forward.")

    def timed(function, field):
        def wrapped(*args, **kwargs):
            before = now()
            output = function(*args, **kwargs)
            steps[-1][field] = steps[-1].get(field, 0.0) + (now() - before)
            return output
        return wrapped

    with ExitStack() as stack:
        stack.callback(engine.model.register_forward_pre_hook(start).remove)
        stack.callback(engine.model.register_forward_hook(end).remove)
        for obj, name, field in (
            (engine, "evaluate_state", "controller"),
            (stage4_control, "solve_visual_protection", "solver"),
            (stage4_control, "audit_writeback", "audit"),
            (stage4_control, "project_length", "projection_checks"),
        ):
            stack.enter_context(patch.object(obj, name, timed(getattr(obj, name), field)))
        row = measured_decode(engine, sample, image, FORMAL_METHODS[method], tokens)
    if len(row["trace"]) != len(steps) or len(steps) != tokens:
        raise RuntimeError("Forward count differs from the fixed token budget.")
    for timing, trace in zip(steps, row["trace"]):
        timing.update(phase=trace["phase"], candidate=trace["candidate_trigger"], applied=trace["actual_trigger"])
    return {**row, "timings": steps}


def summarize(rows):
    steps = [step for row in rows for step in row["timings"]]
    groups = {"prefill": [s for s in steps if s["phase"] == "prefill"],
              "decode": [s for s in steps if s["phase"] == "decode"],
              "candidate": [s for s in steps if s["candidate"]],
              "noncandidate": [s for s in steps if not s["candidate"]]}
    return {name: {"n": len(group), **{
        key: median(step[key] for step in group)
        for key in ("forward", "other_forward", "controller", "solver", "audit", "projection_checks")
    }} for name, group in groups.items() if group}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("stage2-dir", "stage5-dir", "efficiency-dir", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    directory = args.efficiency_dir.resolve()
    original = load_json(directory / "efficiency.json")
    settings = load_json(PROTOCOL)["efficiency"]
    inputs, thresholds, directions, cfg, frozen, data, gate = verified_study(
        args.stage2_dir.resolve(), args.stage5_dir.resolve())
    root, source, inventory, rows = data[settings["suite"]]
    manifest = directory / "manifest.jsonl"
    benchmark = read_jsonl(manifest)
    by_id = {r["id"]: r for r in rows}
    samples = [by_id[s["id"]] for s in read_jsonl(directory / "basis-prefill.jsonl")]
    if (original["settings"] != settings or len(benchmark) != settings["images"]
            or samples[settings["warmup"]:] != benchmark or original["source_manifest_sha256"] != sha256(source)
            or sha256(manifest) != original["signature"]["manifest_sha256"]):
        raise ValueError("Efficiency samples do not match the fixed evaluation.")
    cfg = {**cfg, "caption_max_new_tokens": frozen["formal_chair_max_new_tokens"]}
    info = signature(inputs, cfg, frozen, manifest)
    if info["git_dirty"] or any(info[key] != value for key, value in original["signature"].items() if key != "git_sha"):
        raise ValueError("Replay requires the original frozen environment and a clean checkout.")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = DevelopmentEngine(inputs, thresholds, directions, cfg, directory,
                               mismatch_map((s["image"] for s in samples), cfg["seed"]))
    engine.set_gate(gate)
    engine.profile = frozen["profile"]
    cache_original_bases(engine, root, inventory, samples)
    report = {"signature": info, "settings": settings, "unit": "seconds", "methods": {}}
    for name in ("baseline", "image-protected"):
        path = directory / f"{name}.jsonl"
        reference = verified_rows(path, benchmark, qa=True)
        measured = []
        for index, sample in enumerate(samples):
            row = execute_case(root, inventory, sample, lambda s, im: timed_decode(
                engine, s, im, name, settings["new_tokens"]))
            if row["status"] != "ok":
                raise RuntimeError(f"Profiling failed on {sample['id']}: {row.get('error')}")
            if index < settings["warmup"]:
                continue
            expected = reference[index - settings["warmup"]]
            if any(row[key] != expected[key] for key in ("generated_token_ids", "prompt_ids_sha256",
                                                           "pixel_tensor_sha256", "trace")):
                raise RuntimeError(f"Replay departed from {name} on {sample['id']}.")
            measured.append({"id": row["id"], "timings": row["timings"]})
        report["methods"][name] = {"rows": measured, "summary": summarize(measured), "source_sha256": sha256(path)}
        print(name, report["methods"][name]["summary"], flush=True)
    save_json(args.output, report)


if __name__ == "__main__":
    main()
