"""Use fixed unedited prefixes to select one budget, then compare nested ranks."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

from check_stage0 import git, sha256
from run_stage2 import read_tensor
from stage1_data import atomic_write, jsonl, load_json, read_jsonl, save_json
from stage4_control import STRICT, intervene
from stage4_llava import tensor_digest
from stage5_data import CONFIG, stage2_artifacts
from stage5_gate import choose_gate


METHODS = ("unprotected-min", *STRICT)


class PrefixSweep:
    def __init__(self, run, config, gate, thresholds, directions):
        self.config, self.gate = config, gate
        self.risk_tau = thresholds["revis"]["tau"]
        self.v = directions["visual"][thresholds["selected_layer"]].float()
        self.mapping = load_json(run / "mismatch-map.json")
        index = load_json(run / "basis-index.json")
        samples = read_jsonl(run / "manifest.jsonl")
        self.h = {}
        self.bases = {}
        self.random = {}
        self.ids = {}
        for sample in samples:
            path = run / "baseline/cases" / (sample["id"].replace(":", "-") + ".pt")
            record = read_tensor(path)
            if record["status"] != "ok" or record["id"] != sample["id"]:
                raise ValueError("Budget search requires intact frozen prefix captures.")
            self.h[sample["id"]] = record["state"]
            image = sample["image"]
            self.ids[sample["id"]] = image
            if image in self.bases:
                continue
            raw = read_tensor(run / "basis-cache" / f"{sample['image_id']}.pt")["basis"]
            if tensor_digest(raw) != index[image]["raw_basis_sha256"]:
                raise ValueError(f"Cached visual state changed for {image}.")
            self.bases[image] = torch.linalg.qr(raw.double(), mode="reduced").Q
            key = f"{config['seed']}:{image}".encode()
            seed = int.from_bytes(digest(key).digest()[:8], "big") % (2**63)
            self.random[image] = torch.linalg.qr(
                torch.randn(raw.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)),
                mode="reduced"
            ).Q
        self.triggered = {
            key: h for key, h in self.h.items()
            if torch.dot(h.double(), gate["w"]).item() < gate["theta"]
        }

    def trial(self, rank, rho_ratio, epsilon_ratio, keep_rows=False):
        count = Counter()
        rows = []
        for key, state in self.triggered.items():
            image = self.ids[key]
            current = self.bases[image][:, :rank]
            protect = (current, current, self.bases[self.mapping[image]][:, :rank], self.random[image][:, :rank])
            rho = rho_ratio * state.double().norm().item()
            eps = epsilon_ratio * rho
            outputs, trace = {}, {}
            for method, basis in zip(METHODS, protect):
                out, info = intervene(
                    state, self.gate["w"], self.v, self.gate["theta"], self.risk_tau,
                    rho, current, basis, method, self.config, epsilon_v=eps,
                )
                outputs[method], trace[method] = out, info
                count[f"{method}:applied"] += int(info["actual_trigger"])
                count[f"{method}:total_unreachable"] += int(info["status"] == "total_unreachable")
                count[f"{method}:writeback_rejected"] += int(info["status"] == "writeback_rejected")
                plan = info.get("plan")
                if plan:
                    scale = plan["direction_norm"]
                    if scale is not None and min(plan["parallel_norm"], plan["perpendicular_norm"]) <= 1e-12 * scale:
                        count[f"{method}:near_degenerate"] += 1
            common = all(trace[method]["actual_trigger"] for method in STRICT)
            norms = [trace[method]["actual_norm"] for method in STRICT]
            matched = common and max(norms) - min(norms) <= self.config["norm_match_relative"] * max(norms)
            distinct = matched and all(
                not torch.equal(outputs["image-strict"], outputs[name])
                for name in ("unprotected-min", "mismatch-strict", "random-strict")
            )
            count.update(common=int(common), matched=int(matched), own_distinct=int(distinct))
            if keep_rows:
                rows.append({
                    "id": key, "image": image, "common_reachable": common, "matched_norm": matched,
                    "own_distinct": distinct, "rho": rho, "epsilon_v": eps, "methods": trace,
                })
        return {
            "rank": rank, "rho_ratio": rho_ratio, "epsilon_ratio": epsilon_ratio,
            "fixed_prefixes": len(self.h), "triggered": len(self.triggered),
            "counts": dict(count),
        }, rows


def priority(row):
    counts = row["counts"]
    return tuple(counts.get(key, 0) for key in ("own_distinct", "matched", "common"))


def geometry_distributions(rows):
    result = {}
    for method in METHODS:
        columns = {"a": [], "b": [], "gap": [], "gap_over_b": []}
        for row in rows:
            d = row["methods"][method].get("plan")
            if d is None:
                continue
            columns["a"].append(d["parallel_norm"])
            columns["b"].append(d["perpendicular_norm"])
            columns["gap"].append(d["gap"])
            if d["perpendicular_norm"] > 0:
                columns["gap_over_b"].append(d["gap"] / d["perpendicular_norm"])
        result[method] = {
            key: dict(zip(("min", "p50", "p90", "max"), np.percentile(values, (0, 50, 90, 100)).tolist()))
            if values else None for key, values in columns.items()
        }
    return result


def choose_budget(sweep, config):
    initial = config["initial_rank"]
    grid = [
        sweep.trial(initial, rho, eps)[0]
        for rho, eps in product(config["rho_ratios"], config["epsilon_ratios"])
    ]
    # Prefer a common matched cohort with genuinely different own-image writes,
    # then common coverage. The conservative budget wins an otherwise exact tie.
    winner = max(grid, key=lambda result: (
        *priority(result), -result["rho_ratio"], -result["epsilon_ratio"]
    ))
    rho, eps = winner["rho_ratio"], winner["epsilon_ratio"]
    by_rank = [winner if r == initial else sweep.trial(r, rho, eps)[0] for r in config["rank_candidates"]]
    selected = max(by_rank, key=lambda result: (*priority(result), result["rank"] == initial, -result["rank"]))
    return grid, by_rank, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run = args.run_dir
    config = load_json(args.config)
    baseline = load_json(run / "baseline.json")
    if baseline["status"] != "passed" or baseline["signature"]["config_sha256"] != sha256(args.config):
        raise ValueError("Budget search needs the complete baseline for the original Stage 5 protocol.")
    _, _, t, d = stage2_artifacts(args.stage2_dir)
    torch.set_num_threads(4)
    gate = choose_gate(args.stage2_dir, run, config, t, d)
    sweep = PrefixSweep(run, config, gate, t, d)
    grid, ranks, selected = choose_budget(sweep, config)
    _, fixed = sweep.trial(selected["rank"], selected["rho_ratio"], selected["epsilon_ratio"], keep_rows=True)
    atomic_write(run / "matched-prefixes.jsonl", jsonl(fixed))
    save_json(run / "budget-search.json", {
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "command": sys.argv, "config_sha256": sha256(args.config),
        "gate_sha256": sha256(run / "gate.pt"),
        "rank8_grid": grid, "nested_ranks_at_selected_budget": ranks, "selected": selected,
        "selection_rule": "Maximize distinct own-image edits within the common norm-matched set, then matched and common reachability, then prefer smaller budgets and rank 8.",
        "geometry": geometry_distributions(fixed),
        "matched_prefixes_sha256": sha256(run / "matched-prefixes.jsonl"),
    })
    print("Budget selection:", selected, flush=True)


if __name__ == "__main__":
    main()
