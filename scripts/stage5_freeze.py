"""Publish the measured development decision and the exact formal input digests."""

import argparse
import csv
from pathlib import Path

from check_stage0 import ROOT, sha256
from stage1_data import load_json, save_json
from stage5_data import CONFIG, stage2_artifacts
from stage5_formal import SUITES, suite_inputs


def evidence_criteria(report, budget, config):
    outcomes = report["outcomes"]
    own = outcomes["image-protected"]
    full = own["full"]
    baseline = outcomes["baseline"]["full"]
    latency = own["cached_qa_latency"]
    checks = {
        "higher_f1_than_unprotected": (
            full["qa"]["f1"] > outcomes["unprotected-min"]["full"]["qa"]["f1"]
        ),
        "higher_f1_than_both_wrong_basis_controls": all(
            full["qa"]["f1"] > outcomes[name]["full"]["qa"]["f1"]
            for name in ("mismatch-protected", "random-protected")
        ),
        "matched_distinct_own_image_edit": budget["selected"]["counts"].get("own_distinct", 0) > 0,
        "pair_accuracy_preserved_vs_unprotected": (
            full["pairs"]["both_correct_rate"] >= outcomes["unprotected-min"]["full"]["pairs"]["both_correct_rate"]
        ),
        "caption_recall_within_tolerance": (
            full["caption"]["object_recall"] >= baseline["caption"]["object_recall"] - config["object_recall_tolerance"]
        ),
        "cached_qa_latency_within_limit": (
            latency["median_generation_seconds"] / latency["median_reference_generation_seconds"]
            <= config["max_relative_latency"]
        ),
    }
    return checks


def budget_table(path, budget, sensitivity):
    fields = (
        "search", "rank", "rho_ratio", "epsilon_ratio", "fixed_prefixes", "triggered",
        "unprotected_applied", "own_applied", "mismatch_applied", "random_applied",
        "common_reachable", "norm_matched", "own_distinct",
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        for label, rows in (
            ("rank8_grid", budget["rank8_grid"]),
            ("nested_rank_local", budget["nested_ranks_at_selected_budget"]),
            ("tighter_cap_local", sensitivity["grid"]),
        ):
            for row in rows:
                counts = row["counts"]
                writer.writerow({
                    "search": label,
                    **{key: row[key] for key in fields[1:6]},
                    "unprotected_applied": counts.get("unprotected-min:applied", 0),
                    "own_applied": counts.get("image-strict:applied", 0),
                    "mismatch_applied": counts.get("mismatch-strict:applied", 0),
                    "random_applied": counts.get("random-strict:applied", 0),
                    "common_reachable": counts.get("common", 0),
                    "norm_matched": counts.get("matched", 0),
                    "own_distinct": counts.get("own_distinct", 0),
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--stage5-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/stage5-frozen.json")
    parser.add_argument("--budget-csv", type=Path, default=ROOT / "docs/stage5-budget.csv")
    args = parser.parse_args()
    source, run = args.stage2_dir, args.stage5_dir
    _, inventory, thresholds, _ = stage2_artifacts(source)
    config = load_json(args.config)
    summary = load_json(run / "development-comparison.json")
    base = load_json(run / "baseline.json")
    decoded = load_json(run / "decode.json")
    budget = load_json(run / "budget-search.json")
    gate = load_json(run / "gate-diagnostics.json")
    sensitivity = load_json(run / "sensitivity/summary.json")
    pairs = load_json(run / "formal-pairs/report.json")
    if decoded["status"] != "passed" or base["status"] != "passed":
        raise ValueError("Freeze only an accepted development run.")
    checks = evidence_criteria(summary, budget, config)
    profile = {key: budget["selected"][key] for key in ("rank", "rho_ratio", "epsilon_ratio")}
    formal = {}
    for suite in SUITES:
        _, path, _, rows = suite_inputs(suite, source, run, inventory)
        formal[suite] = {"file": path.name, "sha256": sha256(path), "rows": len(rows),
                         "images": len({row["image_id"] for row in rows})}
    save_json(args.output, {
        "status": "frozen_for_formal_evaluation",
        "interpretation": "image_evidence_specificity" if all(checks.values()) else "geometry_constraint_control",
        "evidence_criteria": checks,
        "matched_fixed_prefix_count": summary["norm_matched"],
        "development_run": run.name,
        "development_config_sha256": sha256(args.config),
        "development_manifest_sha256": base["signature"]["manifest_sha256"],
        "development_comparison_sha256": sha256(run / "development-comparison.json"),
        "baseline_git_sha": base["signature"]["git_sha"],
        "decode_git_sha": decoded["signature"]["git_sha"],
        "budget_search_sha256": sha256(run / "budget-search.json"),
        "tighter_sensitivity_sha256": sha256(run / "sensitivity/summary.json"),
        "gate": gate["selected"], "gate_sha256": sha256(run / "gate.pt"),
        "theta": gate["selected_theta"], "revis_tau": thresholds["revis"]["tau"],
        "layer": thresholds["selected_layer"], "profile": profile,
        "direction_sha256": thresholds["direction_sha256"],
        "primary_comparator": "revis-formula", "primary_metric": "CHAIRi",
        "secondary_metrics": ["POPE-Adversarial F1", "pair both correct", "object recall", "corruption rate"],
        "object_recall_tolerance": config["object_recall_tolerance"],
        "max_relative_latency": config["max_relative_latency"],
        "formal_manifests": formal, "formal_pair_images_sha256": pairs["inventory_sha256"],
        "formal_popegenerative_max_new_tokens": config["qa_max_new_tokens"],
        "formal_chair_max_new_tokens": config["formal_caption_max_new_tokens"],
        "writeback_budget_policy": "Reject any minimum correction whose true writeback violates the affine boundary or either displacement budget.",
    })
    budget_table(args.budget_csv, budget, sensitivity)
    print("Formal freeze:", profile, "evidence criteria", checks)


if __name__ == "__main__":
    main()
