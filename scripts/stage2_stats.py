"""Fit the REVIS mean direction and evaluate frozen calibration thresholds."""

from collections import Counter

import numpy as np
import torch


FACTUAL = ("TP", "TN")
COHORTS = ("TP", "TN", "FP", "FN", "unknown", "failed")


def fit_direction(cases):
    cases = [case for case in cases if case["status"] == "ok"]
    if not cases:
        raise ValueError("No complete extraction contrasts.")
    raw = torch.stack([case["raw"] for case in cases]).double().mean(dim=0)
    prior = torch.stack([case["prior"] for case in cases]).double().mean(dim=0)
    denominator = prior.square().sum(dim=-1, keepdim=True)
    if torch.any(denominator <= 0) or not torch.isfinite(denominator).all():
        raise ValueError("Nonfinite or zero language-prior mean.")
    orthogonal = raw - (raw * prior).sum(dim=-1, keepdim=True) / denominator * prior
    norms = orthogonal.norm(dim=-1, keepdim=True)
    if torch.any(norms <= 0) or not torch.isfinite(norms).all():
        raise ValueError("Nonfinite or zero visual direction after projection.")
    unit = (orthogonal / norms).float()
    # Measure the stored float32 vectors against the actual prior in float64.
    cosine_error = ((unit.double() * prior).sum(dim=-1) / (unit.double().norm(dim=-1) * prior.norm(dim=-1))).abs()
    if not torch.isfinite(cosine_error).all() or cosine_error.max().item() > 1e-6:
        raise RuntimeError("The stored directions are not orthogonal to the measured language prior.")
    direction = {
        "raw": raw.float(),
        "prior": prior.float(),
        "visual": orthogonal.float(),
        "unit_visual": unit,
    }
    report = [
        {
            "layer": layer,
            "raw_norm": raw[layer].norm().item(),
            "prior_norm": prior[layer].norm().item(),
            "visual_norm": norms[layer].item(),
            "unit_norm": unit[layer].norm().item(),
            "orthogonality_abs_cosine": cosine_error[layer].item(),
        }
        for layer in range(raw.shape[0])
    ]
    return direction, report


def cohort(record):
    if record["status"] != "ok":
        return "failed"
    prediction = record["prediction"]
    if prediction == "unknown":
        return "unknown"
    return {
        ("yes", "yes"): "TP", ("no", "no"): "TN",
        ("no", "yes"): "FP", ("yes", "no"): "FN",
    }[record["label"], prediction]


def score_cases(cases, direction):
    unit = direction["unit_visual"].numpy().astype(np.float64)
    valid = [case for case in cases if case["status"] == "ok"]
    values = {}
    if valid:
        hidden = torch.stack([case["state"] for case in valid]).numpy().astype(np.float64)
        dots = np.einsum("nld,ld->nl", hidden, unit)
        norms = np.linalg.norm(hidden, axis=2)
        cosines = -dots / (norms * np.linalg.norm(unit, axis=1))
        if not np.isfinite(cosines).all() or not np.isfinite(dots).all():
            raise ValueError("Nonfinite risk from captured decoder states.")
        values = {
            case["id"]: {
                "revis_risk": cosine.tolist(), "affine_dot": dot.tolist(), "hidden_norm": norm.tolist()
            }
            for case, cosine, dot, norm in zip(valid, cosines, dots, norms)
        }
    return [
        {**{k: v for k, v in case.items() if k != "state"}, **values.get(case["id"], {}), "cohort": cohort(case)}
        for case in cases
    ]


def roc_summary(positives, negatives, cap):
    if len(positives) == 0 or len(negatives) == 0:
        return {"auroc": None, "recall_at_fpr_cap": None}
    scores = np.concatenate((positives, negatives))
    flags = np.arange(len(scores)) < len(positives)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    tp = np.cumsum(flags[order])[ends]
    fp = ends + 1 - tp
    tpr = np.r_[0.0, tp / len(positives)]
    fpr = np.r_[0.0, fp / len(negatives)]
    return {
        "auroc": float(np.trapz(tpr, x=fpr)),
        "recall_at_fpr_cap": float(np.max(tpr[fpr <= cap])),
    }


def describe(values):
    if len(values) == 0:
        return None
    return {
        "mean": float(values.mean()),
        **{key: float(value) for key, value in zip(("p10", "p50", "p90"), np.percentile(values, [10, 50, 90]))},
    }


def measure(values, classes, cap, threshold):
    groups = {name: values[classes == name] for name in COHORTS if name != "failed"}
    fact = values[np.isin(classes, FACTUAL)]
    hall = groups["FP"]
    return {
        "factual": describe(fact),
        "hallucination": describe(hall),
        "distribution_by_cohort": {name: describe(group) for name, group in groups.items()},
        "fp_vs_facts": roc_summary(hall, fact, cap),
        "fp_vs_tn": roc_summary(hall, groups["TN"], cap),
        "trigger_rates": {
            name: float(np.mean(group > threshold)) if threshold is not None and len(group) else None
            for name, group in {**groups, "facts": fact}.items()
        },
    }


def layer_diagnostics(scored, layer_count, config, fitted=None):
    counts = Counter(case["cohort"] for case in scored)
    classes = np.array([case["cohort"] for case in scored if case["status"] == "ok"], dtype=str)
    revis = np.array(
        [case["revis_risk"] for case in scored if case["status"] == "ok"], dtype=float
    ).reshape(-1, layer_count)
    affine = np.array(
        [case["affine_dot"] for case in scored if case["status"] == "ok"], dtype=float
    ).reshape(-1, layer_count)
    norms = np.array(
        [case["hidden_norm"] for case in scored if case["status"] == "ok"], dtype=float
    ).reshape(-1, layer_count)
    facts = np.isin(classes, FACTUAL)
    fp = classes == "FP"
    tn = classes == "TN"
    result = []
    for index in range(layer_count):
        r, a = revis[:, index], affine[:, index]
        if fitted is not None:
            tau, theta = fitted[index]["revis_tau"], fitted[index]["affine_theta"]
        else:
            tau = float(np.percentile(r[facts], config["revis_factual_percentile"])) if facts.any() else None
            theta = float(np.percentile(a[facts], config["affine_factual_percentile"])) if facts.any() else None
        result.append({
            "layer": index,
            "revis_tau": tau,
            "affine_theta": theta,
            "delta": float(r[fp].mean() - r[facts].mean()) if fp.any() and facts.any() else None,
            "revis": measure(r, classes, config["low_fpr_cap"], tau),
            "affine_negative_dot": measure(-a, classes, config["low_fpr_cap"], -theta if theta is not None else None),
            "affine_sign_check": {
                "fp_mean_below_factual": bool(a[fp].mean() < a[facts].mean()) if fp.any() and facts.any() else None,
                "fp_mean_below_tn": bool(a[fp].mean() < a[tn].mean()) if fp.any() and tn.any() else None,
                "fp_mean_w_dot_h": float(a[fp].mean()) if fp.any() else None,
                "tn_mean_w_dot_h": float(a[tn].mean()) if tn.any() else None,
                "fp_mean_hidden_norm": float(norms[fp, index].mean()) if fp.any() else None,
                "tn_mean_hidden_norm": float(norms[tn, index].mean()) if tn.any() else None,
            },
        })
    return {"questions": len(scored), "counts": {name: counts[name] for name in COHORTS}, "layers": result}


def choose_layer(table, min_fp):
    available = [row for row in table["layers"] if row["delta"] is not None]
    positive = [row for row in available if row["delta"] > 0]
    argmax = max(available, key=lambda row: (row["delta"], row["layer"]))["layer"] if available else None
    if table["counts"]["FP"] < min_fp:
        return {"status": "too_few_fp", "selected_layer": None, "argmax_delta_layer": argmax}
    if not positive:
        return {"status": "no_positive_delta", "selected_layer": None, "argmax_delta_layer": argmax}
    return {"status": "selected", "selected_layer": positive[-1]["layer"], "argmax_delta_layer": argmax}
