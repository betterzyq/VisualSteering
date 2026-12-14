"""Record the unedited development baseline, logits, and nested image bases."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import platform
import sys

import torch

from check_stage0 import git, sha256
from stage1_data import jsonl, load_json, read_jsonl, save_json
from stage5_data import CONFIG, load_development, retain, run_group, stage2_artifacts
from stage5_engine import DevelopmentEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    source, run = args.stage2_dir.resolve(), args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    config = load_json(args.config)
    inputs, inventory, thresholds, direction = stage2_artifacts(source)
    rows, mapping = load_development(source, config, inventory)
    with (run / ".stage5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retain(run / "manifest.jsonl", jsonl(rows))
        retain(run / "mismatch-map.json", json.dumps(mapping, sort_keys=True, indent=2) + "\n")
        signature = {
            "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "config_sha256": sha256(args.config), "config": config,
            "stage2_dir": str(source), "model": inputs["model"], "processor": inputs["llava_model_config"],
            "layer": thresholds["selected_layer"], "stage2_manifests": inputs["manifests"],
            "stage2_direction_sha256": thresholds["direction_sha256"], "upstreams": inputs["upstreams"],
            "manifest_sha256": sha256(run / "manifest.jsonl"),
            "mismatch_map_sha256": sha256(run / "mismatch-map.json"),
        }
        sig_path = run / "baseline.json"
        if sig_path.is_file() and load_json(sig_path)["signature"] != signature:
            raise ValueError("Resume the baseline from the original code and input snapshot.")
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        engine = DevelopmentEngine(inputs, thresholds, direction, config, run, mapping)
        state = {
            "signature": signature, "status": "running", "command": sys.argv,
            "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "python": platform.python_version(), "answer_ids": engine.answer_ids,
        }
        save_json(sig_path, state)
        try:
            records = run_group(engine, source, rows, inventory, run / "baseline", "baseline",
                                capture=True, retry=args.retry_failures)
            old = {
                row["id"]: row["generated_token_ids"]
                for name in ("development-scores.jsonl", "development-pairs-scores.jsonl")
                for row in read_jsonl(source / name) if row["status"] == "ok"
            }
            valid = [row for row in records if row["status"] == "ok"]
            aligned = sum(row["id"] in old and row["generated_token_ids"] == old[row["id"]] for row in valid)
            if len(valid) != len(rows) or aligned != len(old) or len(engine.bases) != len(mapping):
                raise RuntimeError("Baseline coverage, cached bases, or Stage 2 token parity failed.")
            save_json(run / "basis-index.json", {key: entry[2] for key, entry in engine.bases.items()})
            state.update(
                status="passed", stage2_qa_token_parity=aligned, counts=dict(Counter(r["split"] for r in valid)),
                distinct_image_bases=len(engine.bases), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
        except Exception as error:
            state.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            save_json(sig_path, state)


if __name__ == "__main__":
    main()
