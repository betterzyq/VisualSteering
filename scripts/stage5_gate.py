"""Diagnose the frozen affine gate and fit one calibration-only linear alternative."""

import numpy as np
import torch

from check_stage0 import sha256
from run_stage2 import read_tensor, save_tensor
from stage1_data import load_json, read_jsonl, save_json
from stage2_stats import cohort, measure, roc_summary


def score_cutoff(negatives, rate):
    if len(negatives) == 0 or not 0 <= rate < 1:
        raise ValueError("A fixed FPR cutoff needs negative scores and a rate in [0,1).")
    limit = int(np.floor(rate * len(negatives)))
    ordered = np.sort(negatives)
    index = len(ordered) - limit - 1
    edge = ordered[index]
    if limit:
        edge += (ordered[index + 1] - edge) / 2
    return float(edge)


def fit_ridge(states, labels, scale):
    # Balance FP against pooled correct answers, with TP and TN equally weighted.
    mass = {"FP": 0.5, "TP": 0.25, "TN": 0.25}
    weights = np.zeros(len(labels))
    for name, weight in mass.items():
        mask = labels == name
        if not mask.any():
            raise ValueError(f"Missing ridge fitting cohort {name}.")
        weights[mask] = weight / np.count_nonzero(mask)
    selected = weights > 0
    x, weights, group = states[selected], weights[selected], labels[selected]
    center = np.sum(x * weights[:, None], axis=0)
    weighted = (x - center) * np.sqrt(weights[:, None])
    gram = weighted @ weighted.T
    penalty = scale * float(np.trace(gram)) / len(gram)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Degenerate ridge fitting states.")
    target = np.where(group == "FP", 1.0, -1.0) * np.sqrt(weights)
    coef = weighted.T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), target)
    length = np.linalg.norm(coef)
    if not np.isfinite(length) or length == 0:
        raise ValueError("The ridge boundary has a degenerate direction.")
    # The controller raises B, while the classifier's score increases towards FP.
    w = -coef / length
    theta = float(np.percentile(states[np.isin(labels, ("TP", "TN"))] @ w, 10))
    return w, theta, penalty


def get_states(rows, directory, layer=None):
    states = []
    for row in rows:
        name = row["id"].replace(":", "-")
        recorded = read_tensor(directory / f"{name}.pt")
        if recorded["id"] != row["id"] or recorded["status"] != "ok":
            raise ValueError(f"Corrupt or missing state for {row['id']}.")
        h = recorded["state"]
        states.append((h if layer is None else h[layer]).double().numpy())
    return np.stack(states)


def diagnose(cal, development, cal_labels, dev_labels, cutoff, cap):
    threshold = score_cutoff(cal[cal_labels == "TN"], cap)
    result = {}
    for name, scores, labels in (
        ("calibration", cal, cal_labels),
        ("development", development, dev_labels),
    ):
        result[name] = {
            **measure(scores, labels, cap, cutoff),
            "fp_vs_tp": roc_summary(scores[labels == "FP"], scores[labels == "TP"], cap),
            "fixed_fpr_threshold": threshold,
            "fixed_fpr_tn_rate": float(np.mean(scores[labels == "TN"] > threshold)),
            "fixed_fpr_fp_recall": float(np.mean(scores[labels == "FP"] > threshold)),
        }
    return result


def choose_gate(source, run, config, thresholds, directions):
    cal_path = source / "calibration-scores.jsonl"
    cal_rows = [r for r in read_jsonl(cal_path) if r["status"] == "ok"]
    all_dev = read_jsonl(run / "baseline/results.jsonl")
    dev_rows = [r for r in all_dev if r["split"] == "qa" and r["status"] == "ok"]
    if len(dev_rows) != 400 or {r["image_id"] for r in cal_rows} & {r["image_id"] for r in all_dev}:
        raise ValueError("Gate selection needs the isolated full development QA cohort.")
    l = thresholds["selected_layer"]
    cal = get_states(cal_rows, source / "cases/calibration", l)
    dev = get_states(dev_rows, run / "baseline/cases")
    cal_labels = np.array([row["cohort"] for row in cal_rows])
    dev_labels = np.array([cohort(row) for row in dev_rows])
    gate_config = config["gate"]
    w = directions["unit_visual"][l].double().numpy()
    theta = thresholds["affine"]["theta"]
    ridge, ridge_theta, penalty = fit_ridge(cal, cal_labels, gate_config["ridge_scale"])
    cap = gate_config["tn_fpr"]
    rev = w / np.linalg.norm(w)
    diagnostics = {
        "revis": diagnose(
            -(cal @ rev) / np.linalg.norm(cal, axis=1),
            -(dev @ rev) / np.linalg.norm(dev, axis=1),
            cal_labels, dev_labels, thresholds["revis"]["tau"], cap,
        ),
        "stage2-affine": diagnose(-cal @ w, -dev @ w, cal_labels, dev_labels, -theta, cap),
        "calibration-ridge": diagnose(-cal @ ridge, -dev @ ridge, cal_labels, dev_labels, -ridge_theta, cap),
    }
    measured = diagnostics["calibration-ridge"]["development"]
    checks = {
        "minimum_fp_tn_auroc": measured["fp_vs_tn"]["auroc"] >= gate_config["min_dev_fp_tn_auc"],
        "minimum_fixed_fpr_recall": measured["fixed_fpr_fp_recall"] >= gate_config["min_dev_fp_trigger_rate"],
        "maximum_tp_trigger": measured["trigger_rates"]["TP"] <= gate_config["max_dev_tp_trigger_rate"],
    }
    selected = "calibration-ridge" if all(checks.values()) else "stage2-affine"
    gate = {"name": selected, "w": torch.from_numpy(ridge if selected == "calibration-ridge" else w),
            "theta": ridge_theta if selected == "calibration-ridge" else theta}
    path = run / "gate.pt"
    save_tensor(path, gate)
    report = {
        "calibration_scores_sha256": sha256(cal_path), "development_baseline_sha256": sha256(run / "baseline/results.jsonl"),
        "layer": l, "ridge_penalty": penalty, "ridge_theta": ridge_theta, "selected": selected,
        "selected_theta": gate["theta"], "criteria": gate_config, "ridge_checks": checks,
        "gate_sha256": sha256(path), "diagnostics": diagnostics,
        "calibration_counts": {str(k): int(np.count_nonzero(cal_labels == k)) for k in np.unique(cal_labels)},
        "development_counts": {str(k): int(np.count_nonzero(dev_labels == k)) for k in np.unique(dev_labels)},
    }
    save_json(run / "gate-diagnostics.json", report)
    print(f"Gate selection: {selected}; calibration-only ridge checks {checks}", flush=True)
    return gate
