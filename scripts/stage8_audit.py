"""Read-only audit of v1 outputs. No model or CUDA inference."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from check_stage0 import ROOT, git, sha256
from run_stage2 import read_tensor
from stage1_data import load_json, read_jsonl, save_json
from stage2_stats import cohort
from stage4_control import intervene
from stage5_gate import get_states, fit_ridge
from stage5_tune import PrefixSweep
from stage6_score import FROZEN, PROTOCOL, caption_result, chair_evaluator, verified_rows
from stage6_metrics import paired_intervals

BASE = "89342e06a9276f2e4f81deb8fe368be24465ff06"
SUITES = {"adversarial": 3000, "chair": 500, "pairs": 80}


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def origin(row):
    for key, name in (("length_reused_from", "length"), ("reused_from", "pope"),
                      ("shared_decode_primary", "shared")):
        if key in row:
            return name
    return "independent"


def geometry(t):
    plan = t["plan"]
    n, a, gap = (plan[k] for k in ("direction_norm", "parallel_norm", "gap"))
    if n <= 0 or not np.isfinite([n, a, gap, t["rho"], t["epsilon_v"]]).all():
        raise ValueError("Invalid geometry")
    feasible = gap / n <= t["rho"] + 1e-10
    return feasible, feasible and gap * a / (n*n) > t["epsilon_v"] + 1e-10


def truncate(base, repo, eos):
    if not repo or repo[-1] != eos or eos in repo[:-1]:
        raise ValueError("Expected exactly one terminal EOS in author output")
    content = base[:-1] if base and base[-1] == eos else base
    return content[:len(repo)-1]


def audit_suites(report, folder, appendix):
    sources, phases, comparisons = [], [], []
    chair, rescued = {}, 0
    for suite, spec in report["suites"].items():
        if sha256(Path(spec["manifest_path"])) != spec["manifest_sha256"]:
            raise ValueError(suite)
        manifest = None
        runs = {}
        for name, item in spec["methods"].items():
            path = Path(item["file"])
            if sha256(path) != item["sha256"]:
                raise ValueError(path)
            new = read_jsonl(path.parents[1] / "manifest.jsonl")
            if manifest is not None and manifest != new:
                raise ValueError("Different method inputs")
            manifest = new
            rows = verified_rows(path, manifest, suite != "chair")
            if Counter(r["status"] for r in rows) != item["statuses"] or set(item["statuses"]) != {"ok"}:
                raise ValueError(path)
            counts = Counter(map(origin, rows))
            sources.append(dict(suite=suite, method=name, n=len(rows),
                                **{k: counts[k] for k in ("independent", "shared", "pope", "length")},
                                result_sha256=item["sha256"]))
            if suite in SUITES:
                runs[name] = {r["id"]: r for r in rows}
        if suite not in SUITES:
            continue
        own = runs["image-protected"]
        if len(own) != SUITES[suite]:
            raise ValueError(suite)
        for name in ("baseline", "unprotected-min", "mismatch-protected", "random-protected"):
            diff = Counter()
            for key, r in own.items():
                other = runs[name][key]
                if any(r[k] != other[k] for k in ("image_sha256", "prompt_ids_sha256", "pixel_tensor_sha256")):
                    raise ValueError(key)
                a, b = r["generated_token_ids"], other["generated_token_ids"]
                diff["sequences"] += a != b
                diff["prefill"] += a[0] != b[0]
                diff["decode"] += a[1:] != b[1:]
                x, y = r.get("yes_no_logit_margin"), other.get("yes_no_logit_margin")
                if x is not None and y is not None:
                    diff["available"] += 1
                    diff["different"] += x != y
            comparisons.append(dict(suite=suite, control=name, n=len(own), sequences_diff=diff["sequences"],
                                    prefill_token_diff=diff["prefill"], decode_suffix_diff=diff["decode"],
                                    prefill_margin_n=diff["available"], margin_diff=diff["different"] if diff["available"] else None))
        for method in ("image-protected", "image-strict"):
            for phase in ("prefill", "decode"):
                counts, reasons, joint = Counter(), Counter(), Counter()
                for key, row in runs[method].items():
                    for t in row["trace"]:
                        if t["phase"] != phase:
                            continue
                        counts["positions"] += 1
                        if not t["candidate_trigger"]:
                            continue
                        feasible, binding = geometry(t)
                        counts.update(trigger=1, free_feasible=feasible, binding=binding,
                                      continuous=t["plan"]["status"] == "applied", written=t["actual_trigger"],
                                      rejected=t["status"] == "writeback_rejected")
                        reason = "+".join(sorted(t.get("rejection_reasons", [])))
                        if reason:
                            reasons[reason] += 1
                        if method == "image-strict" and phase == "prefill":
                            soft = own[key]["trace"][0]
                            if soft["B_before"] != t["B_before"]:
                                raise ValueError(key)
                            if soft["actual_trigger"] and "visual_budget" in reason:
                                joint[reason] += 1
                                rescued += 1
                if method == "image-protected":
                    expected = appendix[suite]["steps"][phase]
                    if counts["trigger"] != expected["triggered"] or counts["free_feasible"] != expected["free_feasible"]:
                        raise ValueError("Appendix differs")
                phases.append(dict(suite=suite, method=method, phase=phase, **counts,
                                   rejection_intersections=str(dict(sorted(reasons.items()))),
                                   soft_accepted_strict_visual=str(dict(sorted(joint.items())))))
        if suite == "chair":
            chair = {k: runs[k] for k in ("baseline", "revis-repo")}
    if rescued != 271 or any(r["sequences_diff"] for r in comparisons if r["control"] != "baseline"):
        raise ValueError("Unexpected v1 comparison")
    for key, data in (("sources", sources), ("positions", phases), ("comparison", comparisons)):
        table(folder / f"{key}.csv", data)
    return chair


def captions(groups, inputs, revis, folder, report):
    tokenizer = AutoTokenizer.from_pretrained(inputs["model_dir"], local_files_only=True)
    eos = tokenizer.eos_token_id
    base, author = groups["baseline"], groups["revis-repo"]
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True).strip()
    cut, early = {}, set()
    for key, row in base.items():
        x, y = row["generated_token_ids"], author[key]["generated_token_ids"]
        if decode(x) != row["answer"] or decode(y) != author[key]["answer"]:
            raise ValueError("Tokenizer differs from original")
        ids = truncate(x, y, eos)
        cut[key] = {**row, "generated_token_ids": ids, "answer": decode(ids)}
        if len(y) < len(x) and y[:-1] == x[:len(y)-1]:
            early.add(key)
    if len(early) != 444:
        raise ValueError("Early prefix count")
    evaluator, truth, provenance = chair_evaluator(revis, Path(inputs["annotations"]), folder / "annotations",
                                                 [r["image_id"] for r in base.values()], load_json(PROTOCOL)["chair"])
    if provenance != report["chair_provenance"]:
        raise ValueError("The frozen scorer changed")
    values, intervals = [], []
    for subset, keys in (("all", list(base)), ("early_equal", [k for k in base if k in early]),
                         ("remaining", [k for k in base if k not in early])):
        contributions = {}
        for name, source in (("baseline", base), ("cut", cut), ("revis-repo", author)):
            rows = [source[k] for k in keys]
            m, ids, terms = caption_result(rows, base, evaluator, truth)
            if subset == "all" and name != "cut" and m != report["suites"]["chair"]["methods"][name]["metrics"]:
                raise ValueError("Recomputed metrics differ")
            values.append(dict(subset=subset, method=name, n=len(rows), **{k: m[k] for k in (
                "hallucinated_mentions", "object_mentions", "CHAIRi", "hallucinated_captions", "CHAIRs",
                "mentioned_true_categories", "annotated_categories", "object_recall", "mean_words",
                "mean_generated_tokens", "repeated_trigram_fraction", "empty")}))
            contributions[name] = terms
        for name, ref in (("cut", "baseline"), ("revis-repo", "baseline"), ("revis-repo", "cut")):
            estimates = paired_intervals(ids, contributions[name], contributions[ref], **report["bootstrap"])
            for metric, item in estimates.items():
                lo, hi = item["percentile_95"]
                intervals.append(dict(subset=subset, method=name, reference=ref, metric=metric,
                                      delta=item["difference"], low=lo, high=hi, n=len(keys),
                                      draws=item["valid_replicates"]))
    table(folder / "captions.csv", values)
    table(folder / "intervals.csv", intervals)


def gates(old, folder):
    source, run = old / "stage2-coco-llava", old / "stage5-development"
    info = load_json(run / "gate-diagnostics.json")
    for path, field in ((source / "calibration-scores.jsonl", "calibration_scores_sha256"),
                        (run / "baseline/results.jsonl", "development_baseline_sha256"),
                        (run / "gate.pt", "gate_sha256")):
        if sha256(path) != info[field]:
            raise ValueError(path)
    cfg = load_json(ROOT / "configs/stage5.json")
    frozen = load_json(FROZEN)
    gate = read_tensor(run / "gate.pt")
    directions = read_tensor(source / "directions.pt")
    thresholds = load_json(source / "thresholds.json")
    sweep = PrefixSweep(run, cfg, gate, thresholds, directions)
    cal = read_jsonl(source / "calibration-scores.jsonl")
    ridge, theta, _ = fit_ridge(get_states(cal, source / "cases/calibration", info["layer"]),
                                np.array([r["cohort"] for r in cal]), cfg["gate"]["ridge_scale"])
    if abs(theta - info["ridge_theta"]) > 1e-8:
        raise ValueError("Ridge refit differs")
    dev = [r for r in read_jsonl(run / "baseline/results.jsonl") if r["split"] == "qa"]
    results = []
    for name, w, cutoff, method in (
        ("stage2-affine", gate["w"], -gate["theta"], "image-protected"),
        ("revis", gate["w"], sweep.risk_tau, "revis-formula"),
        ("calibration-ridge", torch.from_numpy(ridge), -info["ridge_theta"], None),
    ):
        actual = {r["id"]: r["trace"][0] for r in read_jsonl(run / method / "results.jsonl")} if method else {}
        diag = info["diagnostics"][name]["development"]
        for kind, threshold in (("candidate", cutoff), ("fixed_fpr", diag["fixed_fpr_threshold"])):
            counts = Counter()
            for row in dev:
                key, group = row["id"], cohort(row)
                state = sweep.h[key]
                if kind == "candidate" and actual:
                    step = actual[key]
                else:
                    p = frozen["profile"]
                    rho = p["rho_ratio"] * state.double().norm().item()
                    u = sweep.bases[row["image"]][:, :p["rank"]]
                    _, step = intervene(state, w, sweep.v, -threshold, threshold, rho, u, u,
                                        "revis-formula" if name == "revis" else "image-strict",
                                        cfg, epsilon_v=p["epsilon_ratio"] * rho)
                counts[group] += 1
                counts[group, "trigger"] += step["candidate_trigger"]
                counts[group, "written"] += step["actual_trigger"]
            for group in ("TP", "TN", "FP", "FN"):
                n = counts[group]
                trigger, write = counts[group, "trigger"], counts[group, "written"]
                expected = diag["trigger_rates"][group] if kind == "candidate" else {
                    "FP": diag["fixed_fpr_fp_recall"], "TN": diag["fixed_fpr_tn_rate"]}.get(group)
                if expected is not None and abs(trigger/n - expected) > 1e-8:
                    raise ValueError((name, kind, group, trigger/n, expected))
                results.append(dict(score=name, threshold_type=kind, threshold=threshold,
                                    source="logged" if kind == "candidate" and actual else "cpu_prefix_replay",
                                    cohort=group, n=n, triggers=trigger, writes=write, trigger_rate=trigger/n, write_rate=write/n))
    table(folder / "thresholds.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "output", "revis"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    old, folder = args.old.resolve(), args.output.resolve()
    if folder.is_relative_to(old):
        raise ValueError("Keep old results read-only")
    folder.mkdir(parents=True, exist_ok=True)
    inputs = load_json(old / "stage2-coco-llava/inputs.json")
    index = load_json(old / "stage7/provenance.json")
    for r in index["artifacts"].values():
        if sha256(Path(r["path"])) != r["sha256"]:
            raise ValueError(r["path"])
    src = old / "stage6-formal/formal-scores.json"
    report = load_json(src)
    if sha256(src) != index["artifacts"]["statistics"]["sha256"] or report["freeze_sha256"] != sha256(FROZEN):
        raise ValueError("Source archive differs")
    groups = audit_suites(report, folder, load_json(folder / "appendix.json"))
    gates(old, folder)
    captions(groups, inputs, args.revis, folder, report)
    save_json(folder / "run.json", dict(baseline=BASE, commit=git("rev-parse", "HEAD"),
              dirty=bool(git("status", "--porcelain")), report=sha256(src), frozen=sha256(FROZEN),
              inputs=sha256(old / "stage2-coco-llava/inputs.json"),
              tokenizer=sha256(Path(inputs["model_dir"]) / "tokenizer.json"),
              files={p.name: sha256(p) for p in sorted(folder.glob("*.csv"))}))


if __name__ == "__main__":
    main()
