"""Test tighter soft caps after the planned grid yields no distinct matched writes."""

import argparse
import fcntl
from pathlib import Path

import torch

from check_stage0 import git, sha256
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json
from stage4_control import STRICT
from stage5_data import CONFIG, load_development, run_group, stage2_artifacts
from stage5_decode import tuned_artifacts
from stage5_engine import DevelopmentEngine
from stage5_tune import PrefixSweep, priority


EPSILON_RATIOS = (0.01, 0.025, 0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    source, run = args.stage2_dir, args.run_dir
    config = load_json(args.config)
    inputs, inventory, thresholds, direction = stage2_artifacts(source)
    artifact, profile = tuned_artifacts(run, args.config)
    base = load_json(run / "budget-search.json")
    if any(candidate["counts"].get("own_distinct", 0) for candidate in base["rank8_grid"]):
        raise ValueError("The tighter-cap diagnostic is only needed with no distinct planned-grid comparisons.")
    torch.set_num_threads(4)
    output = run / "sensitivity"
    output.mkdir(exist_ok=True)
    report_path = output / "summary.json"
    signature = {
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "budget_sha256": sha256(run / "budget-search.json"),
        "epsilon_ratios": list(EPSILON_RATIOS),
    }
    if not report_path.is_file():
        sweep = PrefixSweep(run, config, artifact, thresholds, direction)
        r, ratio = profile["rank"], profile["rho_ratio"]
        grid = [sweep.trial(r, ratio, eps)[0] for eps in EPSILON_RATIOS]
        chosen = max(grid, key=lambda row: (*priority(row), -row["epsilon_ratio"]))
        _, rows = sweep.trial(r, ratio, chosen["epsilon_ratio"], keep_rows=True)
        atomic_write(output / "matched-prefixes.jsonl", jsonl(rows))
        save_json(report_path, {
            "signature": signature, "status": "exploratory",
            "reason": "The planned grid yielded no matched own-versus-control difference. Probe lower caps near Stage 4 measured cast drift.",
            "grid": grid, "selected": chosen,
            "distinct_matched_ids": [row["id"] for row in rows if row["own_distinct"]],
        })
        print("Tighter-cap sensitivity:", chosen)
    report = load_json(report_path)
    if report["signature"] != signature:
        raise ValueError("Resume this local sensitivity check with the same code and primary budget.")
    ids = set(report["distinct_matched_ids"])
    if not args.replay or not ids:
        return
    with (run / ".stage5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if load_json(run / "decode.json")["status"] != "passed":
            raise ValueError("Complete the primary campaign before replaying sensitivity candidates.")
        samples, mapping = load_development(source, config, inventory)
        engine = DevelopmentEngine(inputs, thresholds, direction, config, run, mapping)
        engine.set_gate(artifact)
        engine.profile = report["selected"]
        for row in read_jsonl(run / "baseline/results.jsonl"):
            engine.current_basis(row, row)
        replay = [row for row in samples if row["id"] in ids]
        completed = {}
        for method in STRICT:
            rows = run_group(engine, source, replay, inventory, output / method, method, retry=True)
            completed[method] = {
                "samples": len(rows), "failures": sum(row["status"] != "ok" for row in rows),
                "ids": {row["id"]: row.get("generated_token_ids") for row in rows},
            }
        report["replay"] = completed
        save_json(report_path, report)
        if any(row["failures"] for row in completed.values()):
            raise RuntimeError("Some tighter-cap diagnostic replays failed.")


if __name__ == "__main__":
    main()
