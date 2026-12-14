"""Run the Stage 4 image-basis smoke experiment from frozen Stage 2 artifacts."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import torch

from check_stage0 import ROOT, git, sha256
from run_stage1 import metrics, parse_answer
from run_stage2 import execute_case, load_inputs, read_tensor
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json
from stage4_audit import fixed_prefix_and_audit, offline_prefill
from stage4_control import METHODS, MINIMUM, STRICT
from stage4_llava import EvidenceExperiment, mismatch_map


def load_study(source, config):
    inputs = load_inputs(source)
    boundary = load_json(source / "thresholds.json")
    pinned = load_json(ROOT / "configs/stage2-thresholds.json")
    if any(pinned.get(key) != value for key, value in boundary.items()):
        raise ValueError("Stage 2 thresholds differ from the pinned calibration artefact.")
    if inputs["manifests"] != pinned["manifest_sha256"] or inputs["image_inventory_sha256"] != pinned["image_inventory_sha256"]:
        raise ValueError("Stage 2 manifest or image inventory differs from the freeze.")
    file = source / boundary["direction_file"]
    if boundary["status"] != "selected" or sha256(file) != boundary["direction_sha256"]:
        raise ValueError("A valid calibrated direction is required.")

    inventory = load_json(source / "images.json")
    qa = read_jsonl(source / "manifests/development.jsonl")[:2 * config["qa_images"]]
    captions = read_jsonl(source / "manifests/development-captions.jsonl")[:config["caption_images"]]
    if (
        len(qa) != 2 * config["qa_images"] or len({row["image"] for row in qa}) != config["qa_images"]
        or Counter(row["label"] for row in qa) != {"yes": config["qa_images"], "no": config["qa_images"]}
        or len({row["image"] for row in captions}) != config["caption_images"]
    ):
        raise ValueError("The requested Stage 4 prefixes are not the expected balanced study sample.")
    rows = [
        {**row, "task": task, "image_sha256": inventory[row["image"]]["sha256"]}
        for task, subset in (("qa", qa), ("caption", captions)) for row in subset
    ]
    mapping = mismatch_map((row["image"] for row in rows), config["seed"])
    if len({row["id"] for row in rows}) != len(rows) or not 0 < config["fixed_prefix_count"] <= len(mapping):
        raise ValueError("The Stage 4 study manifest has duplicate IDs or an invalid fixed-prefix size.")
    return inputs, inventory, boundary, read_tensor(file), rows, mapping


def freeze_inputs(directory, signature, rows, mapping):
    name = directory / "run.json"
    manifest = directory / "manifest.jsonl"
    mapping_path = directory / "mismatch-map.json"
    if name.is_file():
        state = load_json(name)
        if state["signature"] != signature:
            raise ValueError("Resume requires the original configuration, input files, and code.")
        if read_jsonl(manifest) != rows or load_json(mapping_path) != mapping:
            raise ValueError("Experiment manifest or mismatch map has changed.")
        return state
    atomic_write(manifest, jsonl(rows))
    save_json(mapping_path, mapping)
    state = {"signature": signature, "methods": {}, "manifest_sha256": sha256(manifest),
             "mismatch_sha256": sha256(mapping_path), "status": "running", "command": sys.argv}
    save_json(name, state)
    return state


def checked_prefill(engine, source, inventory, rows, directory):
    prefill = directory / "basis-prefill.jsonl"
    if (directory / "audit.json").is_file() and (directory / "basis-index.json").is_file():
        by_id = {row["id"]: row for row in rows}
        for observed in read_jsonl(prefill):
            engine.current_basis(by_id[observed["id"]], observed)
        if set(engine.bases) != set(engine.mapping):
            raise ValueError("Incomplete cached prefill coverage.")
    else:
        refs = offline_prefill(engine, source, inventory, rows, directory)
        fixed_prefix_and_audit(engine, source, inventory, refs, directory)


def summarize(rows):
    qa = [row for row in rows if row["task"] == "qa"]
    captions = [row for row in rows if row["task"] == "caption"]
    valid = [row for row in captions if row["status"] == "ok"]
    steps = [step for row in rows for step in row.get("trace", [])]
    rejected = [step for step in steps if step["status"] == "writeback_rejected"]
    applied = [step for step in steps if step["actual_trigger"]]
    return {
        "qa": metrics(qa),
        "caption": {
            "expected": len(captions), "generated": len(valid),
            "empty": sum(not row["answer"] for row in valid),
            "mean_words": sum(len(row["answer"].split()) for row in valid) / max(len(valid), 1),
            "mean_generated_tokens": sum(len(row["generated_token_ids"]) for row in valid) / max(len(valid), 1),
        },
        "steps": len(steps),
        "candidate_triggers": sum(step["candidate_trigger"] for step in steps),
        "actual_triggers": len(applied),
        "statuses": dict(Counter(step["status"] for step in steps)),
        "writeback_rejection_reasons": dict(Counter(reason for step in rejected for reason in step["rejection_reasons"])),
        "max_applied_current_image_projection": max((step["current_image_projection_change"] for step in applied), default=0),
        "max_applied_constraint_projection": max((step["visual_projection_change"] for step in applied), default=0),
        "max_attempted_constraint_projection": max(
            (step["writeback"]["visual_change"] or 0 for step in steps if "writeback" in step), default=0
        ),
        "failed": sum(row["status"] != "ok" for row in rows),
    }


def run_method(engine, source, inventory, manifest, directory, method, retry):
    calls = engine.online_forwards
    rows = []
    for i, sample in enumerate(manifest, 1):
        file = directory / "samples" / (sample["id"].replace(":", "-") + ".json")
        row = load_json(file) if file.is_file() else None
        if row is not None and any(row[key] != value for key, value in sample.items()):
            raise ValueError(f"Stage 4 result does not match its frozen sample {sample['id']}.")
        if row is None or (retry and row["status"] != "ok"):
            def generate(request, image):
                response, _, _ = engine.generate(request, image, method)
                if request["task"] == "qa":
                    response["prediction"] = parse_answer(response["answer"])
                return response

            row = execute_case(source, inventory, sample, generate)
            save_json(file, row)
            if row["status"] != "ok":
                print(f"{method} {row['id']}: {row['status']} {row['error']['message']}", flush=True)
        rows.append(row)
        if i % 20 == 0 or i == len(manifest):
            print(f"{method}: {i}/{len(manifest)}", flush=True)
    summary = summarize(rows)
    summary["generation_calls_this_attempt"] = engine.online_forwards - calls
    atomic_write(directory / "results.jsonl", jsonl(rows))
    atomic_write(directory / "failures.jsonl", jsonl(row for row in rows if row["status"] != "ok"))
    save_json(directory / "summary.json", summary)
    return rows, summary


def compare(directory, runs, summaries, mapping):
    reference = {row["id"]: row for row in runs["baseline"] if row["status"] == "ok"}
    result = {}
    witnesses = {}
    for method, rows in runs.items():
        changed = Counter()
        for row in rows:
            if row["status"] != "ok" or row["id"] not in reference:
                continue
            ref = reference[row["id"]]
            for key in ("prompt_ids_sha256", "pixel_tensor_sha256", "image_positions", "image_sha256"):
                if row[key] != ref[key]:
                    raise RuntimeError(f"Input mismatch for {method} on {row['id']}.")
            if row["trace"][0]["B_before"] != ref["trace"][0]["B_before"]:
                raise RuntimeError(f"Unedited prefill score differs for {method} on {row['id']}.")
            if method == "mismatch-strict" and row["trace"][0]["constraint_basis_id"] != f"image:{mapping[row['image']]}":
                raise RuntimeError("Mismatch changed something other than the assigned evidence basis.")
            if method in MINIMUM and any(
                step["actual_trigger"] and not all(
                    step["writeback"][key] for key in ("boundary_met", "total_budget_met", "visual_budget_met")
                ) for step in row["trace"]
            ):
                raise RuntimeError("A minimum correction violated the actual writeback constraints.")
            if any(step["image_positions_changed"] for step in row["trace"]):
                raise RuntimeError("A method changed image-token positions.")
            if row["generated_token_ids"] != ref["generated_token_ids"]:
                changed[row["task"]] += 1
            if row["task"] == "qa":
                if ref["prediction"] == row["label"] and row["prediction"] != row["label"]:
                    changed["wrong_after"] += 1
                if ref["prediction"] != row["label"] and row["prediction"] == row["label"]:
                    changed["correct_after"] += 1
            for step in row["trace"]:
                if step["status"] in ("safe", "total_unreachable") and method in MINIMUM:
                    witnesses.setdefault(step["status"], {"sample": row["id"], "method": method, "trace": step})
                if method in MINIMUM and step["actual_trigger"]:
                    witnesses.setdefault("reached_boundary", {"sample": row["id"], "method": method, "trace": step})
        result[method] = {**summaries[method], "changes_vs_baseline": {
            name: changed[name] for name in ("qa", "caption", "correct_after", "wrong_after")
        }}
    save_json(directory / "comparison.json", {"methods": result, "natural_witnesses": witnesses})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage4.json")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    config = load_json(args.config)
    inputs, inventory, boundary, directions, rows, mapping = load_study(args.stage2_dir, config)
    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        engine = EvidenceExperiment(inputs, boundary, directions, config, directory, mapping)
        signature = {
            "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "config": config, "config_sha256": sha256(args.config), "model": inputs["model"],
            "source": str(args.stage2_dir.resolve()), "upstreams": inputs["upstreams"],
            "direction_sha256": boundary["direction_sha256"],
            "stage2_manifests": inputs["manifests"], "processor": inputs["llava_model_config"],
            "layer": boundary["selected_layer"], "theta": engine.theta, "tau": engine.tau,
            "device": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda,
            "python": platform.python_version(), "packages": {
                key: version(key) for key in ("torch", "transformers", "tokenizers", "accelerate", "Pillow", "safetensors")
            },
            "protocol": {"batch_size": 1, "use_cache": True, "greedy": True,
                         "eos_token_id": engine.model.generation_config.eos_token_id},
        }
        state = freeze_inputs(directory, signature, rows, mapping)
        path = directory / "run.json"
        seen, summaries = {}, {}
        try:
            checked_prefill(engine, args.stage2_dir, inventory, rows, directory)
            builds = engine.builds
            for method in METHODS:
                method_dir = directory / method
                torch.cuda.reset_peak_memory_stats()
                if (
                    state["methods"].get(method, {}).get("status") == "passed"
                    and (method_dir / "results.jsonl").is_file() and (method_dir / "summary.json").is_file()
                ):
                    seen[method] = read_jsonl(method_dir / "results.jsonl")
                    summaries[method] = load_json(method_dir / "summary.json")
                    if [row["id"] for row in seen[method]] != [row["id"] for row in rows]:
                        raise ValueError(f"The saved {method} result does not cover the frozen manifest.")
                    continue
                seen[method], summaries[method] = run_method(
                    engine, args.stage2_dir, inventory, rows, method_dir, method, args.retry_failures,
                )
                state["methods"][method] = {
                    "status": "passed" if not summaries[method]["failed"] else "failed",
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                }
                save_json(path, state)
            if engine.builds != builds:
                raise RuntimeError("Free decoding unexpectedly rebuilt a visual basis.")
            compare(directory, seen, summaries, mapping)
            if any(info["failed"] for info in summaries.values()):
                raise RuntimeError("Some Stage 4 samples failed. See per-method failures.jsonl.")
            state.pop("error", None)
            state.update(status="passed", basis_count=len(engine.bases), online_svd_builds=0)
        except Exception as error:
            state.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            save_json(path, state)


if __name__ == "__main__":
    main()
