"""Diagnose held-out gate failure with a calibration-only linear centroid probe."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from check_stage0 import git, sha256
from run_stage2 import read_tensor
from stage1_data import load_json, read_jsonl, save_json
from stage2_stats import roc_summary


def collect_states(root, group, layer):
    path = root / f"{group}-scores.jsonl"
    rows = [row for row in read_jsonl(path) if row["status"] == "ok"]
    states = []
    for row in rows:
        name = row["id"].replace(":", "-")
        case = read_tensor(root / "cases" / group / f"{name}.pt")
        if case["id"] != row["id"] or case["label"] != row["label"]:
            raise ValueError(f"Scored sample metadata mismatch: {row['id']}.")
        states.append(case["state"][layer].double().numpy())
    return rows, np.stack(states)


def fit_probe(states, cohorts, tn_false_triggers):
    fp, tn = states[cohorts == "FP"], states[cohorts == "TN"]
    if not len(fp) or not 0 <= tn_false_triggers < len(tn):
        raise ValueError("The probe requires FP and TN with a nontrivial TN trigger budget.")
    direction = fp.mean(axis=0) - tn.mean(axis=0)
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Calibration centroids do not yield a finite nonzero direction.")
    direction /= length
    sorted_tn = np.sort(tn @ direction)
    boundary = len(tn) - tn_false_triggers - 1
    cutoff = sorted_tn[boundary]
    if tn_false_triggers:
        cutoff += (sorted_tn[boundary + 1] - cutoff) / 2
    return direction, float(cutoff)


def summarize(scores, cohorts, cutoff, cap):
    rates = {}
    for name, count in sorted(Counter(cohorts).items()):
        num = int(np.count_nonzero((cohorts == name) & (scores > cutoff)))
        rates[name] = {"triggered": num, "count": count, "rate": num / count}
    return {
        "fp_vs_tn": roc_summary(scores[cohorts == "FP"], scores[cohorts == "TN"], cap),
        "model_yes_vs_no": roc_summary(
            scores[np.isin(cohorts, ("FP", "TP"))],
            scores[np.isin(cohorts, ("FN", "TN"))],
            cap,
        ),
        "trigger_rates": rates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    run = load_json(root / "run.json")
    boundary = load_json(root / "thresholds.json")
    inputs = load_json(root / "inputs.json")
    index = boundary["selected_layer"]
    if index is None or run["phases"]["develop"]["status"] != "passed":
        raise ValueError("Run the frozen main gate and its development diagnosis first.")

    # Fit entirely on existing calibration cases before reading any development features.
    cal, cal_states = collect_states(root, "calibration", index)
    cal_cohorts = np.array([row["cohort"] for row in cal])
    theta = boundary["affine"]["theta"]
    cal_affine = np.array([-row["affine_dot"][index] for row in cal])
    requested = int(np.count_nonzero((cal_cohorts == "TN") & (cal_affine > -theta)))
    probe, cutoff = fit_probe(cal_states, cal_cohorts, requested)
    dev, dev_states = collect_states(root, "development", index)
    dev_cohorts = np.array([row["cohort"] for row in dev])
    dev_affine = np.array([-row["affine_dot"][index] for row in dev])
    cap = inputs["config"]["calibration"]["low_fpr_cap"]
    report = {
        "scope": "Exploratory diagnostic after the frozen main gate failed held-out discrimination.",
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "main_run_git_sha": run["signature"]["git_sha"],
        "layer": index,
        "probe": "Unit vector pointing from the calibration TN centroid to the FP centroid.",
        "threshold_policy": "Match the affine gate's calibration TN trigger count using a strict upper cutoff.",
        "requested_calibration_tn_triggers": requested,
        "probe_cutoff": cutoff,
        "inputs": {name: sha256(root / name) for name in (
            "calibration-scores.jsonl", "development-scores.jsonl", "thresholds.json"
        )},
        "calibration": {
            "probe": summarize(cal_states @ probe, cal_cohorts, cutoff, cap),
            "affine": summarize(cal_affine, cal_cohorts, -theta, cap),
        },
        "development": {
            "probe": summarize(dev_states @ probe, dev_cohorts, cutoff, cap),
            "affine": summarize(dev_affine, dev_cohorts, -theta, cap),
        },
    }
    save_json(root / "probe-summary.json", report)
    print(f"Probe development FP/TN: {report['development']['probe']}")


if __name__ == "__main__":
    main()
