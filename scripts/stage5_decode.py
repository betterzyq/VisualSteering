"""Free-decode the full development cohort with the frozen Stage 5 candidates."""

import argparse
import fcntl
from pathlib import Path
import sys

import torch

from check_stage0 import git, sha256
from run_stage2 import read_tensor
from stage1_data import load_json, read_jsonl, save_json
from stage5_data import CONFIG, load_development, run_group, stage2_artifacts
from stage5_engine import DevelopmentEngine


CONDITIONS = {
    "revis-formula": "revis-formula", "unprotected-min": "unprotected-min",
    "image-protected": "image-strict", "mismatch-protected": "mismatch-strict",
    "random-protected": "random-strict",
}


def tuned_artifacts(run, config_path):
    gate = load_json(run / "gate-diagnostics.json")
    budget = load_json(run / "budget-search.json")
    file = run / "gate.pt"
    if (sha256(file) != gate["gate_sha256"] or gate["gate_sha256"] != budget["gate_sha256"]
            or sha256(config_path) != budget["config_sha256"]
            or sha256(run / "matched-prefixes.jsonl") != budget["matched_prefixes_sha256"]):
        raise ValueError("The Stage 5 gate or selected budget changed.")
    return read_tensor(file), budget["selected"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    run, source = args.run_dir.resolve(), args.stage2_dir.resolve()
    config = load_json(args.config)
    inputs, inventory, thresholds, direction = stage2_artifacts(source)
    samples, mapping = load_development(source, config, inventory)
    baseline = load_json(run / "baseline.json")
    if (baseline["status"] != "passed" or baseline["signature"]["manifest_sha256"] != sha256(run / "manifest.jsonl")
            or baseline["signature"]["mismatch_map_sha256"] != sha256(run / "mismatch-map.json")
            or baseline["signature"]["config_sha256"] != sha256(args.config)
            or read_jsonl(run / "manifest.jsonl") != samples or load_json(run / "mismatch-map.json") != mapping):
        raise ValueError("Stage 5 input identity differs from the unedited baseline.")
    artifact, profile = tuned_artifacts(run, args.config)
    signature = {
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "baseline": baseline["signature"], "budget_sha256": sha256(run / "budget-search.json"),
        "gate_sha256": sha256(run / "gate.pt"),
    }
    path = run / "decode.json"
    with (run / ".stage5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load_json(path) if path.is_file() else {
            "signature": signature, "command": sys.argv, "conditions": {}, "profile": profile
        }
        if state["signature"] != signature:
            raise ValueError("Resume free decoding with the original code, inputs, and selected budget.")
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        engine = DevelopmentEngine(inputs, thresholds, direction, config, run, mapping)
        engine.set_gate(artifact)
        engine.profile = profile
        cached = read_jsonl(run / "baseline/results.jsonl")
        if len(cached) != len(samples) or any(row["status"] != "ok" for row in cached):
            raise ValueError("Incomplete baseline results.")
        for row in cached:
            engine.current_basis(row, row)
        if set(engine.bases) != set(mapping):
            raise ValueError("The original-prefill basis pool differs from the mismatch mapping.")
        state["status"] = "running"
        save_json(path, state)
        try:
            for name, method in CONDITIONS.items():
                directory = run / name
                complete = state["conditions"].get(name, {}).get("status") == "passed"
                if complete and (directory / "results.jsonl").is_file():
                    continue
                torch.cuda.reset_peak_memory_stats()
                count_before = engine.online_forwards
                result = run_group(engine, source, samples, inventory, directory, method, retry=args.retry_failures)
                failed = sum(row["status"] != "ok" for row in result)
                state["conditions"][name] = {
                    "status": "failed" if failed else "passed", "rows": len(result), "failed": failed,
                    "online_calls_this_attempt": engine.online_forwards - count_before,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                }
                save_json(path, state)
            if engine.builds or any(info["failed"] for info in state["conditions"].values()):
                raise RuntimeError("Unexpected online basis builds or invalid results. See failures.jsonl.")
            state.update(status="passed", online_svd_builds=engine.builds)
            state.pop("error", None)
        except Exception as error:
            state.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            save_json(path, state)


if __name__ == "__main__":
    main()
